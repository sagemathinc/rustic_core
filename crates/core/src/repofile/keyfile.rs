use jiff::Zoned;
use log::warn;
use rand::{Rng, rng};
use scrypt::Params;
use serde_derive::{Deserialize, Serialize};
use serde_with::{base64::Base64, serde_as, skip_serializing_none};

use crate::{
    backend::{FileType, ReadBackend},
    crypto::{CryptoKey, aespoly1305::Key, hasher::hash},
    error::{ErrorKind, RusticError, RusticResult},
    impl_repoid,
    repofile::{RepoFile, RusticTime},
};

/// [`KeyFileErrorKind`] describes the errors that can be returned for `KeyFile`s
#[derive(thiserror::Error, Debug, displaydoc::Display)]
#[non_exhaustive]
pub enum KeyFileErrorKind {
    /// conversion from `{from}` to `{to}` failed for `{x}` : `{source}`
    ConversionFailed {
        from: &'static str,
        to: &'static str,
        x: u32,
        source: std::num::TryFromIntError,
    },
}

pub(crate) type KeyFileResult<T> = Result<T, KeyFileErrorKind>;

pub(super) mod constants {
    /// Returns the number of bits of the given type.
    pub(super) const fn num_bits<T>() -> usize {
        // Needed for MSRV 1.76
        #![allow(unused_qualifications)]
        std::mem::size_of::<T>() * 8
    }

    /// Maximum memory `scrypt` may allocate for a key file, i.e. `128 * r * (N + p)` bytes.
    ///
    /// Key files are read from the backend before the password is checked, so their parameters
    /// can't be trusted. Keys created by rustic use 128 MiB, keys created by restic at most 60 MiB.
    pub(super) const MAX_SCRYPT_MEMORY: u128 = 1 << 30;

    /// Maximum work for `scrypt` for a key file, i.e. `128 * r * N * p`. The runtime grows linearly
    /// with it; keys created by rustic or restic need about `2^27`, i.e. less than a second.
    pub(super) const MAX_SCRYPT_WORK: u128 = 1 << 32;
}

impl_repoid!(KeyId, FileType::Key);

/// Key files describe information about repository access keys.
///
/// They are usually stored in the repository under `/keys/<ID>`
#[serde_as]
#[skip_serializing_none]
#[derive(Serialize, Deserialize, Debug, PartialEq, Eq)]
pub struct KeyFile {
    /// Hostname where the key was created
    pub hostname: Option<String>,

    /// User which created the key
    pub username: Option<String>,

    #[serde_as(as = "Option<RusticTime>")]
    /// Creation time of the key
    pub created: Option<Zoned>,

    /// The used key derivation function (currently only `scrypt`)
    pub kdf: String,

    /// Parameter N for `scrypt`
    #[serde(rename = "N")]
    pub n: u32,

    /// Parameter r for `scrypt`
    pub r: u32,

    /// Parameter p for `scrypt`
    pub p: u32,

    /// The key data encrypted by `scrypt`
    #[serde_as(as = "Base64")]
    pub data: Vec<u8>,

    /// The salt used with `scrypt`
    #[serde_as(as = "Base64")]
    pub salt: Vec<u8>,
}

impl RepoFile for KeyFile {
    const TYPE: FileType = FileType::Key;
    const ENCRYPTED: bool = false;
    type Id = KeyId;
}

impl KeyFile {
    /// The work `scrypt` does for this key file (see [`constants::MAX_SCRYPT_WORK`])
    fn scrypt_work(&self) -> u128 {
        128 * u128::from(self.r) * u128::from(self.n) * u128::from(self.p)
    }

    /// Generate a Key using the key derivation function from [`KeyFile`] and a given password
    ///
    /// # Arguments
    ///
    /// * `passwd` - The password to use for the key derivation function
    ///
    /// # Errors
    ///
    /// * If the parameters of the key derivation function are invalid
    /// * If the parameters of the key derivation function exceed the memory or work limits
    /// * If the output length of the key derivation function is invalid
    ///
    /// # Returns
    ///
    /// The generated key
    pub fn kdf_key(&self, passwd: &impl AsRef<[u8]>) -> RusticResult<Key> {
        // scrypt allocates `128 * r * (N + p)` bytes and its runtime grows with `128 * r * N * p`
        let (n, r, p) = (u128::from(self.n), u128::from(self.r), u128::from(self.p));
        if n == 0
            || 128 * r * (n + p) > constants::MAX_SCRYPT_MEMORY
            || self.scrypt_work() > constants::MAX_SCRYPT_WORK
        {
            return Err(RusticError::new(
                ErrorKind::Key,
                "The scrypt parameters N = `{n}`, r = `{r}`, p = `{p}` of the key file are invalid or exceed the supported limits. Please check the key file.",
            )
            .attach_context("n", self.n.to_string())
            .attach_context("r", self.r.to_string())
            .attach_context("p", self.p.to_string()));
        }

        let params = Params::new(
            log_2(self.n).map_err(|err| {
                RusticError::with_source(
                    ErrorKind::Internal,
                    "Calculating log2 failed. Please check the key file and password.",
                    err,
                )
            })?,
            self.r,
            self.p,
        )
        .map_err(|err| {
            RusticError::with_source(
                ErrorKind::Key,
                "Invalid scrypt parameters. Please check the key file and password.",
                err,
            )
        })?;

        let mut key = [0; 64];
        scrypt::scrypt(passwd.as_ref(), &self.salt, &params, &mut key).map_err(|err| {
            RusticError::with_source(
                ErrorKind::Key,
                "Output length invalid. Please check the key file and password.",
                err,
            )
        })?;

        Ok(Key::from_slice(&key))
    }

    /// Extract a key from the data of the [`KeyFile`] using the given key.
    /// The key usually should be the key generated by [`kdf_key()`](Self::kdf_key)
    ///
    /// # Arguments
    ///
    /// * `key` - The key to use for decryption
    ///
    /// # Errors
    ///
    /// * If the data could not be deserialized
    ///
    /// # Returns
    ///
    /// The extracted key
    pub fn key_from_data(&self, key: &Key) -> RusticResult<Key> {
        let dec_data = key.decrypt_data(&self.data)?;

        // (what is wrong isn't told: the message could quote the key)
        serde_json::from_slice::<MasterKey>(&dec_data)
            .ok()
            .filter(|key| (key.encrypt.len(), key.mac.k.len(), key.mac.r.len()) == (32, 16, 16))
            .map(|key| key.key())
            .ok_or_else(|| {
                RusticError::new(
                    ErrorKind::Key,
                    "The master key in the key file is malformed. Please check the key file.",
                )
            })
    }

    /// Extract a key from the data of the [`KeyFile`] using the key
    /// from the derivation function in combination with the given password.
    ///
    /// # Arguments
    ///
    /// * `passwd` - The password to use for the key derivation function
    ///
    /// # Errors
    ///
    /// * If the parameters of the key derivation function are invalid
    ///
    /// # Returns
    ///
    /// The extracted key
    pub fn key_from_password(&self, passwd: &impl AsRef<[u8]>) -> RusticResult<Key> {
        self.key_from_data(&self.kdf_key(passwd)?)
    }

    /// Generate a new [`KeyFile`] from a given key and password.
    ///
    /// # Arguments
    ///
    /// * `key` - The key to use for encryption
    /// * `passwd` - The password to use for the key derivation function
    /// * `hostname` - The hostname to use for the [`KeyFile`]
    /// * `username` - The username to use for the [`KeyFile`]
    /// * `with_created` - Whether to set the creation time of the [`KeyFile`] to the current time
    ///
    /// # Errors
    ///
    /// * If the output length of the key derivation function is invalid
    /// * If the [`KeyFile`] could not be serialized
    ///
    /// # Returns
    ///
    /// The generated [`KeyFile`]
    pub fn generate(
        key: Key,
        passwd: &impl AsRef<[u8]>,
        hostname: Option<String>,
        username: Option<String>,
        with_created: bool,
    ) -> RusticResult<Self> {
        let masterkey = MasterKey::from_key(key);
        let params = Params::RECOMMENDED;
        let mut salt = vec![0; 64];
        rng().fill_bytes(&mut salt);

        let mut key = [0; 64];
        scrypt::scrypt(passwd.as_ref(), &salt, &params, &mut key).map_err(|err| {
            RusticError::with_source(
                ErrorKind::Key,
                "Output length invalid. Please check the key file and password.",
                err,
            )
        })?;

        let key = Key::from_slice(&key);

        let json_byte_vec = serde_json::to_vec(&masterkey).map_err(|err| {
            RusticError::with_source(
                ErrorKind::Key,
                "Could not serialize as JSON byte vector.",
                err,
            )
            .ask_report()
        })?;

        let data = key.encrypt_data(&json_byte_vec)?;

        Ok(Self {
            hostname,
            username,
            kdf: "scrypt".to_string(),
            n: 2_u32.pow(u32::from(params.log_n())),
            r: params.r(),
            p: params.p(),
            created: with_created.then(Zoned::now),
            data,
            salt,
        })
    }

    /// Get a [`KeyFile`] from the backend
    ///
    /// # Arguments
    ///
    /// * `be` - The backend to use
    /// * `id` - The id of the [`KeyFile`]
    ///
    /// # Errors
    ///
    /// * If the [`KeyFile`] could not be deserialized/read from the backend
    ///
    /// # Returns
    ///
    /// The [`KeyFile`] read from the backend
    fn from_backend<B: ReadBackend>(be: &B, id: &KeyId) -> RusticResult<Self> {
        Self::from_bytes(&be.read_full(FileType::Key, id)?, id)
    }

    /// The [`KeyFile`] with this content; `id` is for the error.
    fn from_bytes(data: &[u8], id: &KeyId) -> RusticResult<Self> {
        serde_json::from_slice(data).map_err(|err| {
            RusticError::with_source(
                ErrorKind::Key,
                "Couldn't deserialize the data for key `{key_id}`.",
                err,
            )
            .attach_context("key_id", id.to_string())
        })
    }
}

/// Calculate the logarithm to base 2 of the given number
///
/// # Arguments
///
/// * `x` - The number to calculate the logarithm to base 2 of
///
/// # Errors
///
/// * If the conversion from `u32` to `u8` failed
///
/// # Returns
///
/// The logarithm to base 2 of the given number
fn log_2(x: u32) -> KeyFileResult<u8> {
    assert!(x > 0);
    Ok(u8::try_from(constants::num_bits::<u32>()).map_err(|err| {
        KeyFileErrorKind::ConversionFailed {
            from: "usize",
            to: "u8",
            x,
            source: err,
        }
    })? - u8::try_from(x.leading_zeros()).map_err(|err| KeyFileErrorKind::ConversionFailed {
        from: "u32",
        to: "u8",
        x,
        source: err,
    })? - 1)
}

/// The mac of a [`Key`]
///
/// This is used to verify the integrity of the key
#[serde_as]
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Mac {
    /// The key used for the mac
    #[serde_as(as = "Base64")]
    pub k: Vec<u8>,

    /// The random value used for the mac
    #[serde_as(as = "Base64")]
    pub r: Vec<u8>,
}

/// The master key of a [`Key`]
///
/// This is used to encrypt the key
#[serde_as]
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct MasterKey {
    /// The mac of the key
    pub mac: Mac,
    /// The encrypted key
    #[serde_as(as = "Base64")]
    pub encrypt: Vec<u8>,
}

impl Default for MasterKey {
    fn default() -> Self {
        Self::from_key(Key::new())
    }
}

impl MasterKey {
    /// Create a random [`MasterKey`]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a [`MasterKey`] from a [`Key`]
    ///
    /// # Arguments
    ///
    /// * `key` - The key to create the [`MasterKey`] from
    ///
    /// # Returns
    ///
    /// The created [`MasterKey`]
    pub(crate) fn from_key(key: Key) -> Self {
        let (encrypt, k, r) = key.to_keys();
        Self {
            encrypt,
            mac: Mac { k, r },
        }
    }

    /// Get the [`Key`] from the [`MasterKey`]
    pub(crate) fn key(&self) -> Key {
        Key::from_keys(&self.encrypt, &self.mac.k, &self.mac.r)
    }
}

/// Get a [`KeyFile`] from the backend
///
/// # Arguments
///
/// * `be` - The backend to use
/// * `id` - The id of the [`KeyFile`]
/// * `passwd` - The password to use
///
/// # Errors
///
// TODO!: Add errors!
pub(crate) fn key_from_backend<B: ReadBackend>(
    be: &B,
    id: &KeyId,
    passwd: &impl AsRef<[u8]>,
) -> RusticResult<Key> {
    KeyFile::from_backend(be, id)?.key_from_password(passwd)
}

/// `sb cloud`: a key file that asks for more `scrypt` work than this is tried by [`find_key_for`] after the others. Ones
/// created by rustic ask for `2^27`, by restic at most about `2^28`.
const ORDINARY_SCRYPT_WORK: u128 = 1 << 28;

/// `sb cloud`: the most `scrypt` work [`find_key_for`] does over all key files: that of 64 as rustic creates them,
/// about 20 seconds. A count of files isn't limited: cheap ones could then use the limit up.
const MAX_TOTAL_SCRYPT_WORK: u128 = 2 * constants::MAX_SCRYPT_WORK;

/// `sb cloud`: [`find_key_for`] stops reading when it can't read this many key files in a row: it's likely the storage
/// that fails, and each read has used up its retries.
const MAX_FAILED_READS: usize = 3;

/// `sb cloud`: what [`find_key_for`] found out about the key files that didn't open the repository.
#[derive(Default)]
struct KeySearch {
    work: u128,
    /// The password opens them, but their key doesn't fit
    opened: usize,
    not_opened: usize,
    not_usable: usize,
    not_tried: usize,
    read_error: Option<Box<RusticError>>,
    file_error: Option<Box<RusticError>>,
}

impl KeySearch {
    fn unusable(&mut self, id: &KeyId, err: Box<RusticError>) {
        warn!("key {id} can't be used: {}", err.display_log());
        self.not_usable += 1;
        let _ = self.file_error.get_or_insert(err);
    }

    /// The key of `file` and what `fits` returned, if the password opens it, it fits and there is work left for it.
    fn try_file<T>(
        &mut self,
        id: KeyId,
        file: &KeyFile,
        passwd: &impl AsRef<[u8]>,
        fits: &mut impl FnMut(Key) -> RusticResult<Option<T>>,
    ) -> RusticResult<Option<(Key, KeyId, T)>> {
        let cost = file.scrypt_work();
        // (one over the limit for a single key file is refused by `kdf_key`, before any work)
        if cost <= constants::MAX_SCRYPT_WORK {
            if self.work + cost > MAX_TOTAL_SCRYPT_WORK {
                self.not_tried += 1;
                return Ok(None); // (a cheaper one can still be tried)
            }
            self.work += cost;
        }
        match file.key_from_password(passwd) {
            Ok(key) => {
                if let Some(found) = fits(key)? {
                    return Ok(Some((key, id, found)));
                }
                self.opened += 1;
            }
            Err(err) if err.is_code("C001") => self.not_opened += 1,
            Err(err) => self.unusable(&id, err),
        }
        Ok(None)
    }

    /// Why no key file opened the repository.
    fn into_error(self) -> Box<RusticError> {
        if self.opened + self.not_opened + self.not_tried == 0 && self.file_error.is_none() {
            if let Some(err) = self.read_error {
                return err; // (no key file could be read at all: this says nothing about the password)
            }
        }
        if self.opened + self.not_usable + self.not_tried == 0 {
            return no_key_for_password();
        }
        let reasons: Vec<_> = [
            (self.not_opened, "key file(s) it doesn't open"),
            (self.opened, "key file(s) it opens, but whose key doesn't decrypt the config file"),
            (self.not_usable, "key file(s) that can't be read or used"),
            (self.not_tried, "key file(s) that were not tried"),
        ]
        .into_iter()
        .filter(|(n, _)| *n > 0)
        .map(|(n, what)| format!("{n} {what}"))
        .collect();
        let msg = "The repository couldn't be opened with the given password. It has {reasons}.";
        // (a file that couldn't be read says more than one that was read and is no key file: it may be the right one)
        match self.read_error.or(self.file_error) {
            Some(err) => RusticError::with_source(ErrorKind::Key, msg, err),
            None => RusticError::new(ErrorKind::Key, msg),
        }
        .attach_context("reasons", reasons.join(", "))
    }
}

/// `sb cloud`: the first key that the password opens and that `fits`, with what `fits` returned. The key files are read
/// and tried one at a time in listing order, but those that ask for more than the ordinary work after all others,
/// cheapest first; once one fits, no other is read. One that can't be read or used, or whose key doesn't fit, is passed
/// over: it doesn't stop another one from opening the repository.
///
/// Whoever can add files to the storage can add key files. One whose content doesn't hash to its name is passed over
/// before any `scrypt` work, and costly ones can't use up the work the ordinary ones need.
///
/// `fits` gives `None` for a key that doesn't fit, and an error for what no other key would change.
///
/// # Errors
///
/// * If listing the key files fails
/// * If `fits` fails
/// * If no key fits: `C002` when the password opened none and nothing else was wrong. Otherwise the error says all
///   that was: keys that opened but didn't fit, key files that couldn't be used, key files not tried (the work is
///   limited). When no key file could be read, the first read's error.
pub(crate) fn find_key_for<B: ReadBackend, T>(
    be: &B,
    passwd: &impl AsRef<[u8]>,
    mut fits: impl FnMut(Key) -> RusticResult<Option<T>>,
) -> RusticResult<(Key, KeyId, T)> {
    let ids = be.list(FileType::Key)?;
    let mut search = KeySearch::default();
    let mut costly = Vec::new();
    let mut failed_reads = 0;
    for (n, id) in ids.iter().enumerate() {
        if failed_reads == MAX_FAILED_READS {
            search.not_tried += ids.len() - n;
            break;
        }
        let key_id = KeyId(*id);
        let data = match be.read_full(FileType::Key, id) {
            Ok(data) => data,
            Err(err) => {
                warn!("key {key_id} can't be read: {}", err.display_log());
                failed_reads += 1;
                search.not_usable += 1;
                let _ = search.read_error.get_or_insert(err);
                continue;
            }
        };
        failed_reads = 0;
        if hash(&data) != *id {
            let err = RusticError::new(
                ErrorKind::Key,
                "Key file `{key_id}` is damaged: its content doesn't match its name.",
            )
            .attach_context("key_id", key_id.to_string());
            search.unusable(&key_id, err);
            continue;
        }
        match KeyFile::from_bytes(&data, &key_id) {
            Ok(file) if file.scrypt_work() > ORDINARY_SCRYPT_WORK => costly.push((key_id, file)),
            Ok(file) => {
                if let Some(found) = search.try_file(key_id, &file, passwd, &mut fits)? {
                    return Ok(found);
                }
            }
            Err(err) => search.unusable(&key_id, err),
        }
    }
    costly.sort_by_key(|(_, file)| file.scrypt_work());
    for (key_id, file) in &costly {
        if let Some(found) = search.try_file(*key_id, file, passwd, &mut fits)? {
            return Ok(found);
        }
    }
    Err(search.into_error())
}

/// The error for a password that opens no key file (as [`find_key_in_backend`] gives it).
pub(crate) fn no_key_for_password() -> Box<RusticError> {
    RusticError::new(
        ErrorKind::Credentials,
        "The password that has been entered, seems to be incorrect. No suitable key found for the given password. Please check your password and try again.",
    ).attach_error_code("C002")
}

/// Find a [`KeyFile`] in the backend that fits to the given password and return the contained key.
/// If a key hint is given, only this key is tested.
/// This is recommended for a large number of keys.
///
/// # Arguments
///
/// * `be` - The backend to use
/// * `passwd` - The password to use
/// * `hint` - The key hint to use
///
/// # Errors
///
/// * If no suitable key was found
///
/// # Returns
///
/// The found key
#[allow(dead_code)] // (open uses find_key_for; kept for upstream)
pub(crate) fn find_key_in_backend<B: ReadBackend>(
    be: &B,
    passwd: &impl AsRef<[u8]>,
    hint: Option<&KeyId>,
) -> RusticResult<(Key, KeyId)> {
    if let Some(id) = hint {
        Ok((key_from_backend(be, id, passwd)?, *id))
    } else {
        for id in be.list(FileType::Key)? {
            match key_from_backend(be, &id.into(), passwd) {
                Ok(key) => return Ok((key, KeyId(id))),
                Err(err) if err.is_code("C001") => {}
                Err(err) => return Err(err),
            }
        }

        Err(RusticError::new(
            ErrorKind::Credentials,
            "The password that has been entered, seems to be incorrect. No suitable key found for the given password. Please check your password and try again.",
        ).attach_error_code("C002"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    // (from_keys would panic on it)
    fn a_master_key_of_a_wrong_length_is_an_error() -> RusticResult<()> {
        let password = "test";
        let mut file = KeyFile::generate(Key::new(), &password, None, None, false)?;
        assert!(file.key_from_password(&password).is_ok());
        let kdf_key = file.kdf_key(&password)?;
        for (encrypt, k, r) in [(31, 16, 16), (32, 15, 16), (32, 16, 17)] {
            let key = MasterKey { mac: Mac { k: vec![0; k], r: vec![0; r] }, encrypt: vec![0; encrypt] };
            file.data = kdf_key.encrypt_data(&serde_json::to_vec(&key).unwrap())?;
            let err = file.key_from_password(&password).unwrap_err();
            assert!(err.to_string().contains("malformed"), "{err}");
        }
        Ok(())
    }
}
