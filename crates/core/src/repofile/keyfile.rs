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

    /// Maximum memory `scrypt` may allocate for a key file, i.e. `128 * r * (N + p + 1)` bytes.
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

    /// The memory `scrypt` allocates for this key file (see [`constants::MAX_SCRYPT_MEMORY`])
    fn scrypt_memory(&self) -> u128 {
        128 * u128::from(self.r) * (u128::from(self.n) + u128::from(self.p) + 1)
    }

    /// The work [`find_key_for`] counts for this key file: `scrypt`'s, but at least that of `N = 16`. For a smaller `N`,
    /// the hashing before and after the part that `N` repeats is what takes the time.
    fn counted_work(&self) -> u128 {
        128 * u128::from(self.r) * u128::from(self.n.max(16)) * u128::from(self.p)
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
        let params = self.kdf_params()?;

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

    /// The `scrypt` parameters, checked: no memory is allocated and no work done
    fn kdf_params(&self) -> RusticResult<Params> {
        // scrypt allocates `128 * r * (N + p + 1)` bytes and its runtime grows with `128 * r * N * p`. (This limits what
        // one key file may ask for at all; what a search counts and adds up is `counted_work`)
        if self.n == 0
            || self.scrypt_memory() > constants::MAX_SCRYPT_MEMORY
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

        Params::new(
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
        })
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

/// `sb cloud`: the limits of [`find_key_for`].
struct Limits {
    /// A key file that asks for more `scrypt` work than this is a costly one: it is tried after the others
    ordinary_work: u128,
    /// So is one that asks for more memory than this, in bytes
    ordinary_memory: u128,
    /// The most `scrypt` work over all costly key files. There is no limit over the ordinary ones: every one is tried
    costly_work: u128,
    /// The most costly key files kept in memory, the cheapest ones
    costly_files: usize,
    /// After this long the search says that it is slow
    slow: std::time::Duration,
    /// The largest key file read, in bytes
    file_size: u32,
    /// The longest salt used, in bytes: `scrypt` reads it again and again, which its work doesn't count
    salt: usize,
    /// After this many failed reads in a row, the search goes on only if the config file can be found, which is one small
    /// request: each read has used up its retries, and a key file alone can be unreadable
    failed_reads: usize,
}

/// Key files created by rustic have less than 1 KiB, a salt of 64 bytes and ask for `2^27` of work, about a third of a
/// second, and as many bytes of memory. Those created by restic ask for less memory (`N = 2^15`, `r = 8`) and, by `p`, for
/// what takes half a second where they are created: `p` up to 6 has been seen. Ordinary is up to four times rustic's work,
/// which is `p` up to 16, and a little less than twice its memory. All of these are tried, however many there are: key
/// files added by someone else can make an open slow, but not refuse the right password of an ordinary key file. The
/// costly ones together get the work of two that ask for the most one may; each asks for about `2^28` at least, so some 32
/// of them use that up. Added ones can thus refuse the right password of a costly key file, and each may take up to
/// [`constants::MAX_SCRYPT_MEMORY`] while it is tried.
const LIMITS: Limits = Limits {
    ordinary_work: 1 << 29,
    // (rustic's is `2^27` and 2 KiB)
    ordinary_memory: 1 << 28,
    costly_work: 2 * constants::MAX_SCRYPT_WORK,
    costly_files: 64,
    slow: std::time::Duration::from_secs(20),
    file_size: 64 * 1024,
    salt: 128,
    failed_reads: 3,
};

/// `sb cloud`: what [`find_key_for`] found out about the key files that didn't open the repository.
#[derive(Default)]
struct KeySearch {
    /// The password opens them, but their key doesn't fit
    opened: usize,
    not_opened: usize,
    not_usable: usize,
    not_tried: usize,
    read_error: Option<Box<RusticError>>,
    file_error: Option<Box<RusticError>>,
}

impl KeySearch {
    /// (The warning says which file and what kind of problem, never the error's text: that can quote the storage's answer)
    fn unusable(&mut self, id: &KeyId, what: &'static str, err: Box<RusticError>) {
        warn!("key file {id} is passed over: {what}");
        self.not_usable += 1;
        let _ = self.file_error.get_or_insert(err);
    }

    /// The key of `file` and what `fits` returned, if the password opens it and it fits.
    fn try_file<T>(
        &mut self,
        id: KeyId,
        file: &KeyFile,
        passwd: &impl AsRef<[u8]>,
        fits: &mut impl FnMut(Key) -> RusticResult<Option<T>>,
    ) -> RusticResult<Option<(Key, KeyId, T)>> {
        match file.key_from_password(passwd) {
            Ok(key) => {
                if let Some(found) = fits(key)? {
                    return Ok(Some((key, id, found)));
                }
                self.opened += 1;
            }
            Err(err) if err.is_code("C001") => self.not_opened += 1,
            Err(err) => self.unusable(&id, "its key can't be used", err),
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
        let err = match self.read_error.or(self.file_error) {
            Some(err) => RusticError::with_source(ErrorKind::Key, msg, err),
            None => RusticError::new(ErrorKind::Key, msg),
        }
        .attach_context("reasons", reasons.join(", "));
        err.attach_error_code(if self.not_tried > 0 { "SB01" } else { "SB02" })
    }
}

/// `sb cloud`: the first key that the password opens and that `fits`, with what `fits` returned. The key files are read
/// and tried one at a time in listing order, but those that ask for more than the ordinary work after all others,
/// cheapest first; once one fits, no other is read. One that can't be read or used, or whose key doesn't fit, is passed
/// over: it doesn't stop another one from opening the repository.
///
/// Whoever can add files to the storage can add key files. One whose content doesn't hash to its name is passed over
/// before any `scrypt` work, one whose parameters aren't allowed costs none, and only costly ones can be left untried
/// as long as the storage can be read.
///
/// `first` is the key file to begin with, if it is there, a costly one too: when it fits, no other is read, and the others
/// only make the listing longer. It is checked as any other, and when it doesn't fit, or isn't there, the search is as
/// without it.
///
/// `fits` gives `None` for a key that doesn't fit, and an error for what no other key would change.
///
/// # Errors
///
/// * If listing the key files fails
/// * If `fits` fails
/// * If no key fits: `C002` when the password opened none and nothing else was wrong, `SB01` when key files were left
///   untried (one of them may be the right one), else `SB02`. For the last two the error says all
///   that was: keys that opened but didn't fit, key files that couldn't be used, key files not tried (see
///   [`Limits`]). When none was read and all
///   that was wrong is failed reads, the first one's error.
pub(crate) fn find_key_for<B: ReadBackend, T>(
    be: &B,
    first: Option<&KeyId>,
    passwd: &impl AsRef<[u8]>,
    fits: impl FnMut(Key) -> RusticResult<Option<T>>,
) -> RusticResult<(Key, KeyId, T)> {
    find_key_within(&LIMITS, be, first, passwd, fits)
}

fn find_key_within<B: ReadBackend, T>(
    limits: &Limits,
    be: &B,
    first: Option<&KeyId>,
    passwd: &impl AsRef<[u8]>,
    mut fits: impl FnMut(Key) -> RusticResult<Option<T>>,
) -> RusticResult<(Key, KeyId, T)> {
    let mut files = be.list_with_size(FileType::Key)?;
    if let Some(place) = first.and_then(|first| files.iter().position(|(id, _)| *id == **first)) {
        files[..=place].rotate_right(1);
    }
    let mut search = KeySearch::default();
    let mut costly = Vec::new();
    let (mut failed_reads, mut storage_fails) = (0, false);
    let start = std::time::Instant::now();
    let mut said = false;
    // (said once, before the first key file that is tried after that long)
    let mut slow = |tried: &KeySearch| {
        if !said && start.elapsed() >= limits.slow {
            said = true;
            warn!("the search for a key file that the password opens is slow: {} of {} did not", tried.not_opened, files.len());
        }
    };
    for (n, (id, size)) in files.iter().enumerate() {
        let key_id = KeyId(*id);
        slow(&search);
        if *size == 0 || *size > limits.file_size {
            let err = RusticError::new(
                ErrorKind::Key,
                "Key file `{key_id}` has `{size}` bytes, which isn't the size of a key file.",
            )
            .attach_context("key_id", key_id.to_string())
            .attach_context("size", size.to_string());
            search.unusable(&key_id, "it doesn't have the size of a key file", err);
            continue;
        }
        if failed_reads == limits.failed_reads {
            failed_reads = 0;
            storage_fails = !be.list(FileType::Config).is_ok_and(|ids| !ids.is_empty());
        }
        if storage_fails {
            search.not_tried += files.len() - n;
            break;
        }
        // (as many bytes as were listed: no more is held in memory, whatever is stored there)
        let data = match be.read_partial(FileType::Key, id, false, 0, *size) {
            Ok(data) => data,
            Err(err) => {
                warn!("key file {key_id} is passed over: it can't be read");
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
            search.unusable(&key_id, "its content doesn't match its name", err);
            continue;
        }
        let file = match KeyFile::from_bytes(&data, &key_id) {
            Ok(file) => file,
            Err(err) => {
                search.unusable(&key_id, "it isn't a key file", err);
                continue;
            }
        };
        // (before it counts for any work: one that asks for what isn't allowed does none)
        let params = file.kdf_params().and_then(|_| {
            if file.salt.len() <= limits.salt {
                return Ok(());
            }
            Err(RusticError::new(
                ErrorKind::Key,
                "The salt of key file `{key_id}` is too long.",
            )
            .attach_context("key_id", key_id.to_string()))
        });
        if let Err(err) = params {
            search.unusable(&key_id, "its scrypt parameters aren't supported", err);
        } else if first != Some(&key_id)
            && (file.counted_work() > limits.ordinary_work || file.scrypt_memory() > limits.ordinary_memory)
        {
            // (the cheapest ones are kept, in the order they are tried in)
            let place = costly.partition_point(|(_, other): &(_, KeyFile)| other.counted_work() <= file.counted_work());
            costly.insert(place, (key_id, file));
            if costly.len() > limits.costly_files {
                let _ = costly.pop();
                search.not_tried += 1;
            }
        } else if let Some(found) = search.try_file(key_id, &file, passwd, &mut fits)? {
            return Ok(found);
        }
    }
    if !costly.is_empty() {
        warn!("no other key file opens the repository: trying {} that ask for much work or memory, which can take long", costly.len());
    }
    let mut work = 0;
    for (key_id, file) in &costly {
        slow(&search);
        work += file.counted_work();
        if work > limits.costly_work {
            search.not_tried += 1; // (nor is any after it: they ask for as much or more)
        } else if let Some(found) = search.try_file(*key_id, file, passwd, &mut fits)? {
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
    use crate::Id;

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

    /// Key files by id, in listing order
    #[derive(Debug, Default)]
    struct Keys(std::collections::BTreeMap<Id, bytes::Bytes>);

    impl ReadBackend for Keys {
        fn location(&self) -> String {
            String::new()
        }
        fn list_with_size(&self, _: FileType) -> RusticResult<Vec<(Id, u32)>> {
            Ok(self.0.iter().map(|(id, data)| (*id, u32::try_from(data.len()).unwrap())).collect())
        }
        fn read_full(&self, _: FileType, _: &Id) -> RusticResult<bytes::Bytes> {
            unimplemented!()
        }
        fn read_partial(&self, _: FileType, id: &Id, _: bool, offset: u32, length: u32) -> RusticResult<bytes::Bytes> {
            Ok(self.0[id].slice(offset as usize..(offset + length) as usize))
        }
        fn warmup_path(&self, _: FileType, _: &Id) -> String {
            unimplemented!()
        }
    }

    /// A key file of `password` with `2^(log_n + 10)` of scrypt work, all of it allowed
    fn key_file(password: &str, log_n: u32) -> KeyFile {
        let mut file = KeyFile::generate(Key::new(), &password, None, None, false).unwrap();
        (file.n, file.r, file.p) = (1 << log_n, 8, 1);
        let master = serde_json::to_vec(&MasterKey::new()).unwrap();
        file.data = file.kdf_key(&password).unwrap().encrypt_data(&master).unwrap();
        file
    }

    /// The place in `files`, listed in this order, of the one that opens with the password `right`; or the error
    fn search(limits: &Limits, files: &[KeyFile]) -> Result<usize, String> {
        search_from(limits, None, files)
    }

    /// [`search`], beginning with the one at this place
    fn search_from(limits: &Limits, first: Option<usize>, files: &[KeyFile]) -> Result<usize, String> {
        let mut keys = Keys::default();
        let mut ids = Vec::new();
        for (n, file) in files.iter().enumerate() {
            let mut data = serde_json::to_vec(file).unwrap();
            // (spaces, which JSON allows, until the hash begins with the place)
            while !hash(&data).to_hex().starts_with(&format!("{n:02x}")) {
                data.push(b' ');
            }
            ids.push(hash(&data));
            let _ = keys.0.insert(hash(&data), data.into());
        }
        find_key_within(limits, &keys, first.map(|n| KeyId(ids[n])).as_ref(), &"right", |_| Ok(Some(())))
            .map(|(_, id, ())| ids.iter().position(|i| *i == *id).unwrap())
            .map_err(|err| format!("{err} {err:?}"))
    }

    #[test]
    fn costly_key_files_come_last_and_their_work_is_limited() {
        // (2^15 is ordinary; costly ones may do 2^19 in all)
        let limits = Limits { ordinary_work: 1 << 15, costly_work: 1 << 19, ..LIMITS };
        let wrong = |log_n| key_file("wrong", log_n);
        let not_tried = |n: usize| move |err: &String| err.contains(&format!("{n} key file(s) that were not tried"));

        // costly ones listed first, with all the work there is: the ordinary one is tried before them
        assert_eq!(search(&limits, &[wrong(9), wrong(8), key_file("right", 5)]), Ok(2));
        // a costly one that is right, listed after a costlier one that would leave too little
        assert_eq!(search(&limits, &[wrong(9), key_file("right", 8)]), Ok(1));
        // exactly all the work, and then one more
        assert_eq!(search(&limits, &[wrong(8), key_file("right", 8)]), Ok(1));
        let err = search(&limits, &[wrong(8), wrong(8), key_file("right", 8)]).unwrap_err();
        assert!(not_tried(1)(&err) && err.contains("SB01"), "{err}");
        // the one to begin with is tried at once, though it is costly and there is an ordinary one that is right
        let files = [key_file("right", 5), wrong(8), key_file("right", 9)];
        assert_eq!(search_from(&limits, Some(2), &files), Ok(2));
        // what is refused counts for no work: these would leave none
        let salted = || KeyFile { salt: vec![0; limits.salt + 1], ..wrong(8) };
        assert_eq!(search(&limits, &[salted(), salted(), key_file("right", 8)]), Ok(2));
        // one that asks for more memory comes last too, though its work is ordinary
        let little = Limits { ordinary_memory: 1 << 15, ..limits };
        assert_eq!(search(&little, &[key_file("right", 5), wrong(4), key_file("right", 4)]), Ok(2));
        // of more costly ones than are kept the cheapest are, wherever they are listed
        let limits = Limits { costly_files: 16, ..limits };
        let mut files: Vec<_> = (0..20).map(|_| wrong(7)).collect();
        files.push(key_file("right", 6));
        assert_eq!(search(&limits, &files), Ok(20));
        let err = search(&limits, &files[..20]).unwrap_err();
        assert!(not_tried(16)(&err) && err.contains("4 key file(s) it doesn't open"), "{err}");
        // exactly as many as are kept, and then one more
        let keep = |costly_files| Limits { costly_files, ..limits };
        assert_eq!(search(&keep(2), &[wrong(7), key_file("right", 7)]), Ok(1));
        let err = search(&keep(1), &[wrong(7), key_file("right", 7)]).unwrap_err();
        assert!(not_tried(1)(&err), "{err}");
        // what is refused, what is left untried and what doesn't open are told apart
        let mut refused = wrong(5);
        refused.r = 0;
        let err = search(&limits, &[refused, wrong(5), wrong(9), wrong(9)]).unwrap_err();
        for part in ["2 key file(s) it doesn't open", "1 key file(s) that can't be read or used", "1 key file(s) that were not tried"] {
            assert!(err.contains(part), "no `{part}` in {err}");
        }
    }

    std::thread_local! {
        /// The lines logged by this thread, thus by its test
        static LOGGED: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    struct Logger;
    impl log::Log for Logger {
        fn enabled(&self, _: &log::Metadata<'_>) -> bool {
            true
        }
        fn log(&self, record: &log::Record<'_>) {
            LOGGED.with_borrow_mut(|lines| lines.push(format!("{} {}", record.level(), record.args())));
        }
        fn flush(&self) {}
    }

    #[test]
    fn a_slow_search_says_so_once() {
        use std::time::Duration;
        log::set_logger(&Logger).unwrap();
        log::set_max_level(log::LevelFilter::Trace);
        let after = |slow| Limits { ordinary_work: 1 << 15, slow, ..LIMITS };
        // (each key file opens with the password, but its key doesn't fit, which takes `pause`)
        let warned = |slow, sizes: &[u32], pause| {
            let mut keys = Keys::default();
            for log_n in sizes {
                let data = serde_json::to_vec(&key_file("right", *log_n)).unwrap();
                let _ = keys.0.insert(hash(&data), data.into());
            }
            let _ = LOGGED.take();
            let found = find_key_within(&after(slow), &keys, None, &"right", |_| {
                std::thread::sleep(pause);
                Ok(None::<()>)
            });
            assert!(found.is_err());
            LOGGED.take().into_iter().filter(|line| line.starts_with("WARN ") && !line.contains("passed over"))
                .collect::<Vec<_>>()
        };
        let is_slow = |line: &String| line.contains("is slow");
        let is_costly = |line: &String| line.contains("trying 2 that ask for much work");

        let lines = warned(Duration::ZERO, &[5, 5, 5], Duration::ZERO);
        assert!(lines.len() == 1 && is_slow(&lines[0]), "{lines:?}");
        // the costly ones are announced, and a search that gets slow only while it tries them says so too
        let lines = warned(Duration::from_secs(1), &[6, 6], Duration::from_millis(1100));
        assert!(lines.len() == 2 && lines.iter().any(is_costly) && lines.iter().any(is_slow), "{lines:?}");
        // one that isn't slow, and has no costly ones to try, says nothing
        assert_eq!(warned(Duration::MAX, &[5, 5], Duration::ZERO), Vec::<String>::new());
    }

    #[test]
    // (someone else's keys, or planted ones: they only take time)
    fn ordinary_key_files_are_all_tried() {
        // more work than all costly ones may do, and a wrong password is one still
        let limits = Limits { ordinary_work: 1 << 15, costly_work: 1 << 16, ..LIMITS };
        let mut files: Vec<_> = (0..40).map(|_| key_file("wrong", 5)).collect();
        let err = search(&limits, &files).unwrap_err();
        assert!(err.contains("password that has been entered") && !err.contains("not tried"), "{err}");
        files.push(key_file("right", 5));
        assert_eq!(search(&limits, &files), Ok(40));

        // and any number of them, or of files that are no key files
        let cheap = serde_json::to_vec(&key_file("wrong", 1)).unwrap();
        let mut keys = Keys::default();
        for n in 0..3000 {
            let data = [if n % 2 == 0 { cheap.clone() } else { b"{}".to_vec() }, vec![b' '; n]].concat();
            let _ = keys.0.insert(hash(&data), data.into());
        }
        let mut right = serde_json::to_vec(&key_file("right", 5)).unwrap();
        while !hash(&right).to_hex().starts_with("fff") {
            right.push(b' ');
        }
        let id = hash(&right);
        let _ = keys.0.insert(id, right.into());
        assert!(keys.0.range(..id).count() > 2900);
        let found = find_key_within(&LIMITS, &keys, None, &"right", |_| Ok(Some(())));
        assert_eq!(*found.unwrap().1, id);
    }

    #[test]
    fn the_key_files_of_rustic_and_restic_are_ordinary() -> RusticResult<()> {
        let mut file = KeyFile::generate(Key::new(), &"test", None, None, false)?;
        assert_eq!(file.counted_work() * 4, LIMITS.ordinary_work);
        assert!((LIMITS.ordinary_memory / 2..LIMITS.ordinary_memory).contains(&file.scrypt_memory()));
        // (`restic key add` has been seen to use these with p up to 6)
        (file.n, file.r, file.p) = (1 << 15, 8, 6);
        assert!(file.counted_work() * 2 < LIMITS.ordinary_work);
        // one that asks for the most is tried though another one does before it
        assert_eq!(LIMITS.costly_work, 2 * constants::MAX_SCRYPT_WORK);
        // the block that scrypt works in counts too: without it this asks for exactly what is allowed
        let mut large = key_file("right", 1);
        (large.n, large.r, large.p) = (1, 1 << 22, 1);
        assert_eq!(large.scrypt_memory() - (128 << 22), constants::MAX_SCRYPT_MEMORY);
        assert!(large.kdf_params().is_err());
        // as many costly ones are kept as can be tried: the cheapest ones ask for much memory, not work
        (file.n, file.r, file.p) = (1 << 21, 1, 1);
        assert!(file.scrypt_memory() > LIMITS.ordinary_memory);
        assert!(file.counted_work() * u128::try_from(LIMITS.costly_files).unwrap() > LIMITS.costly_work);
        // a tiny N doesn't make one cheaper than N = 16
        (file.n, file.r, file.p) = (2, 8, 1 << 17);
        assert!(file.counted_work() > LIMITS.ordinary_work && file.scrypt_work() < LIMITS.ordinary_work);
        Ok(())
    }
}
