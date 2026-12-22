#![allow(missing_docs)]
use std::{
    fs::File,
    io::Read,
    sync::{Arc, LazyLock, Mutex},
};

use anyhow::Result;
use bytes::Bytes;
use rstest::rstest;
use rustic_core::{
    BytesList, ConfigOptions, Credentials, ErrorKind, FileType, Id, KeyOptions, ReadBackend, Repository,
    RepositoryBackends, RepositoryOptions, RusticError, RusticResult, WriteBackend, repofile::KeyId,
};
use rustic_testing::backend::in_memory_backend::InMemoryBackend;
use sha2::{Digest, Sha256};

#[rstest]
#[case("test", true)]
#[case("test2", true)]
#[case("wrong", false)]
fn test_working_keys_passes(#[case] password: &str, #[case] should_work: bool) -> Result<()> {
    let be = InMemoryBackend::new();
    add_to_be(&be, FileType::Config, "tests/fixtures/config")?;
    add_to_be(&be, FileType::Key, "tests/fixtures/key1")?;
    add_to_be(&be, FileType::Key, "tests/fixtures/key2")?;

    let be = RepositoryBackends::new(Arc::new(be), None);
    let options = RepositoryOptions::default();
    let credentials = Credentials::password(password);
    let repo = Repository::new(&options, &be)?;
    if should_work {
        assert!(repo.open(&credentials).is_ok());
    } else {
        assert!(
            repo.open(&credentials)
                .is_err_and(|err| err.is_incorrect_password())
        );
    }
    Ok(())
}

#[test]
// using an invalid keyfile: Here the data in the keyfile is not valid
fn test_keys_failing_passes() -> Result<()> {
    let be = InMemoryBackend::new();
    add_to_be(&be, FileType::Config, "tests/fixtures/config")?;
    add_to_be(&be, FileType::Key, "tests/fixtures/key-failing")?;

    let be = RepositoryBackends::new(Arc::new(be), None);
    let options = RepositoryOptions::default();
    let repo = Repository::new(&options, &be)?;
    assert!(
        repo.open(&Credentials::password("test"))
            .is_err_and(|err| !err.is_incorrect_password())
    );
    Ok(())
}

#[rstest]
#[case::zero_n(0, 8, 6)]
#[case::excessive_memory(1 << 31, 8, 1)]
#[case::excessive_work(1 << 15, 8, 1 << 20)]
// using a keyfile with invalid or excessive scrypt parameters: The key must be rejected
// before running scrypt instead of panicking, aborting on allocation failure or running for hours
fn test_keys_with_excessive_scrypt_params_fail(
    #[case] n: u32,
    #[case] r: u32,
    #[case] p: u32,
) -> Result<()> {
    let mut key: serde_json::Value =
        serde_json::from_slice(&std::fs::read("tests/fixtures/key1")?)?;
    key["N"] = n.into();
    key["r"] = r.into();
    key["p"] = p.into();

    let be = InMemoryBackend::new();
    add_to_be(&be, FileType::Config, "tests/fixtures/config")?;
    add_bytes_to_be(&be, FileType::Key, serde_json::to_vec(&key)?)?;

    let be = RepositoryBackends::new(Arc::new(be), None);
    let options = RepositoryOptions::default();
    let repo = Repository::new(&options, &be)?;
    assert!(
        repo.open(&Credentials::password("test"))
            .is_err_and(|err| !err.is_incorrect_password())
    );
    Ok(())
}

/// `sb cloud`: a repository whose files can fail to be read, and that records what is read. The password `test` opens
/// `key()`, whose master key decrypts `config()`; `other_key()` has the same master key and another password.
#[derive(Debug, Default)]
struct TestBackend {
    be: InMemoryBackend,
    /// The key files, in listing order; the tests name them by their place here
    keys: Vec<Id>,
    unreadable: Vec<(FileType, Id)>,
    /// The config can be found only this many times (None: always)
    finds: Mutex<Option<usize>>,
    /// Afterwards listing it fails, or with this gives nothing
    then_lists_none: bool,
    read: Mutex<Vec<(FileType, Id)>>,
}

const CONFIG: Id = Id::new([1; 32]);

impl TestBackend {
    /// With the config `config` and the key files `keys`, listed in this order, each named by its content's hash
    fn new(config: Vec<u8>, keys: impl IntoIterator<Item = Vec<u8>>) -> Result<Self> {
        let mut be = Self::default();
        be.write_bytes(FileType::Config, &CONFIG, false, config.into())?;
        for (n, key) in keys.into_iter().enumerate() {
            let (id, key) = named(u8::try_from(n)?, key);
            be.add_key(id, key)?;
        }
        Ok(be)
    }

    fn add_key(&mut self, id: Id, key: Vec<u8>) -> Result<()> {
        assert!(self.keys.last().is_none_or(|last| *last < id));
        self.keys.push(id);
        Ok(self.write_bytes(FileType::Key, &id, false, key.into())?)
    }

    fn unreadable_keys(mut self, places: impl IntoIterator<Item = usize>) -> Self {
        self.unreadable.extend(places.into_iter().map(|n| (FileType::Key, self.keys[n])));
        self
    }
}

/// `key` with spaces added (JSON allows them) until its hash begins with the byte `first`, and that hash
fn named(first: u8, mut key: Vec<u8>) -> (Id, Vec<u8>) {
    loop {
        let hash: [u8; 32] = Sha256::digest(&key).into();
        if hash[0] == first {
            return (Id::new(hash), key);
        }
        key.push(b' ');
    }
}

impl ReadBackend for TestBackend {
    fn location(&self) -> String {
        self.be.location()
    }
    fn list_with_size(&self, tpe: FileType) -> RusticResult<Vec<(Id, u32)>> {
        if let (FileType::Config, Some(left)) = (tpe, self.finds.lock().unwrap().as_mut()) {
            let Some(one_less) = left.checked_sub(1) else {
                if self.then_lists_none {
                    return Ok(Vec::new());
                }
                return Err(RusticError::new(ErrorKind::Backend, "the listing failed"));
            };
            *left = one_less;
        }
        let mut list = self.be.list_with_size(tpe)?;
        list.sort_unstable();
        Ok(list)
    }
    fn read_full(&self, tpe: FileType, id: &Id) -> RusticResult<Bytes> {
        self.read.lock().unwrap().push((tpe, *id));
        if self.unreadable.contains(&(tpe, *id)) {
            return Err(RusticError::new(ErrorKind::Backend, "the storage failed"));
        }
        self.be.read_full(tpe, id)
    }
    fn read_partial(&self, tpe: FileType, id: &Id, cacheable: bool, offset: u32, length: u32) -> RusticResult<Bytes> {
        self.read.lock().unwrap().push((tpe, *id));
        if self.unreadable.contains(&(tpe, *id)) {
            return Err(RusticError::new(ErrorKind::Backend, "the storage failed"));
        }
        self.be.read_partial(tpe, id, cacheable, offset, length)
    }
    fn warmup_path(&self, tpe: FileType, id: &Id) -> String {
        self.be.warmup_path(tpe, id)
    }
}

impl WriteBackend for TestBackend {
    fn create(&self) -> RusticResult<()> {
        self.be.create()
    }
    fn write_bytes(&self, tpe: FileType, id: &Id, cacheable: bool, buf: BytesList) -> RusticResult<()> {
        self.be.write_bytes(tpe, id, cacheable, buf)
    }
    fn remove(&self, tpe: FileType, id: &Id, cacheable: bool) -> RusticResult<()> {
        self.be.remove(tpe, id, cacheable)
    }
}

/// Opens `be` with the password `test`: the place of the key used, or the error (its text and whether it is the
/// wrong-password error); the places of the key files read; and the number of times the config was.
fn open(be: TestBackend) -> Result<(Result<usize, (String, bool)>, Vec<usize>, usize)> {
    let be = Arc::new(be);
    let place = |id: &Id| be.keys.iter().position(|key| key == id).unwrap();
    let repo = Repository::new(&RepositoryOptions::default(), &RepositoryBackends::new(be.clone(), None))?;
    let opened = repo
        .open(&Credentials::password("test"))
        .map(|repo| place(&repo.key_id().unwrap()))
        .map_err(|err| (format!("{err} {err:?}"), err.is_incorrect_password()));
    let read = be.read.lock().unwrap();
    let keys = read.iter().filter(|(tpe, _)| *tpe == FileType::Key).map(|(_, id)| place(id)).collect();
    Ok((opened, keys, read.iter().filter(|(tpe, _)| *tpe == FileType::Config).count()))
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("tests/fixtures/{name}")).unwrap()
}

/// A new repository's config, its key file (password `test`) and another one (password `other`)
static REPOSITORY: LazyLock<[Vec<u8>; 3]> = LazyLock::new(|| {
    let be = Arc::new(InMemoryBackend::new());
    let key_opts = KeyOptions::default();
    let repo = Repository::new(&RepositoryOptions::default(), &RepositoryBackends::new(be.clone(), None))
        .unwrap()
        .init(&Credentials::password("test"), &key_opts, &ConfigOptions::default())
        .unwrap();
    let key = repo.key_id().unwrap();
    let other = repo.add_key("other", &key_opts).unwrap();
    let config = be.list(FileType::Config).unwrap()[0];
    [(FileType::Config, config), (FileType::Key, *key), (FileType::Key, *other)]
        .map(|(tpe, id)| be.read_full(tpe, &id).unwrap().to_vec())
});
fn config() -> Vec<u8> {
    REPOSITORY[0].clone()
}
fn key() -> Vec<u8> {
    REPOSITORY[1].clone()
}
fn other_key() -> Vec<u8> {
    REPOSITORY[2].clone()
}

/// `key()` with `field` changed to `value`
fn key_with(field: &str, value: impl Into<serde_json::Value>) -> Vec<u8> {
    let mut key: serde_json::Value = serde_json::from_slice(&key()).unwrap();
    key[field] = value.into();
    serde_json::to_vec(&key).unwrap()
}

/// A key file whose parameters ask for `2^(log_n + 7)` bytes and as much work
fn costly_key(log_n: u32) -> Vec<u8> {
    let mut key: serde_json::Value = serde_json::from_slice(&key()).unwrap();
    (key["N"], key["r"], key["p"]) = ((1_u32 << log_n).into(), 1.into(), 1.into());
    serde_json::to_vec(&key).unwrap()
}

/// A key file the password `test` opens, with another master key: `config` isn't encrypted with it
fn stray_key() -> Vec<u8> {
    let be = Arc::new(InMemoryBackend::new());
    let _ = Repository::new(&RepositoryOptions::default(), &RepositoryBackends::new(be.clone(), None))
        .unwrap()
        .init(&Credentials::password("test"), &KeyOptions::default(), &ConfigOptions::default())
        .unwrap();
    be.read_full(FileType::Key, &be.list(FileType::Key).unwrap()[0]).unwrap().to_vec()
}

const NOT_A_KEY: &[u8] = b"not a key file";

#[rstest]
#[case::not_json(NOT_A_KEY.to_vec())]
#[case::damaged_data(fixture("key-failing"))]
#[case::too_little_data(key_with("data", "AAAA"))]
#[case::excessive_scrypt(key_with("N", 1_u32 << 31))]
#[case::another_password(other_key())]
#[case::another_master_key(stray_key())]
// whatever is wrong with another key file, a good one opens the repository, listed after it or before it; nothing
// listed after the good one is read, and the config is read once
fn a_good_key_opens_whatever_the_others_are(#[case] other: Vec<u8>) -> Result<()> {
    let keys = [other.clone(), key(), other];
    let (opened, keys, configs) = open(TestBackend::new(config(), keys)?)?;
    assert_eq!((opened, keys, configs), (Ok(1), vec![0, 1], 1));
    Ok(())
}

#[test]
// the same for key files that can't be read, however many, unless the storage as a whole fails
fn a_good_key_opens_after_unreadable_ones() -> Result<()> {
    let be = || TestBackend::new(config(), [vec![other_key(); 7], vec![key()]].concat());
    let (opened, read, _) = open(be()?.unreadable_keys(0..7))?;
    assert_eq!((opened, read), (Ok(7), (0..8).collect()));

    // the storage fails once the open has found the config: three reads show it, and no more are made
    let failing = |finds| -> Result<_> {
        let be = be()?.unreadable_keys(1..8);
        *be.finds.lock().unwrap() = Some(finds);
        open(be)
    };
    let (opened, read, _) = failing(1)?;
    let (text, wrong_password) = opened.unwrap_err();
    assert!(!wrong_password && text.contains("the storage failed") && text.contains("4 key file(s) that were not tried"), "{text}");
    assert_eq!(read, [0, 1, 2, 3]);
    // (it fails later: three more)
    assert_eq!(failing(2)?.1, [0, 1, 2, 3, 4, 5, 6]);

    // (the same when the config is no longer listed)
    let mut be2 = be()?.unreadable_keys(1..8);
    be2.then_lists_none = true;
    *be2.finds.lock().unwrap() = Some(1);
    assert_eq!(open(be2)?.1, [0, 1, 2, 3]);

    // only failed reads in a row count: with one that works among them, the config isn't looked for again
    let be = be()?.unreadable_keys([0, 1, 3, 4]);
    *be.finds.lock().unwrap() = Some(1);
    assert_eq!(open(be)?.0, Ok(7));

    // none can be read: the storage's error itself, and nothing about the password
    let (text, wrong_password) = open(TestBackend::new(config(), [key()])?.unreadable_keys([0]))?.0.unwrap_err();
    assert!(!wrong_password && text.contains("the storage failed") && !text.contains("password"), "{text}");
    // (listed after one that is no key file: what it says of the storage is what the error quotes)
    let (text, _) = open(TestBackend::new(config(), [NOT_A_KEY.to_vec(), key()])?.unreadable_keys([1]))?.0.unwrap_err();
    assert!(text.contains("the storage failed") && !text.contains("Couldn't deserialize"), "{text}");
    Ok(())
}

#[rstest]
#[case::empty(Vec::new(), "0")]
#[case::too_large([key(), vec![b' '; 65536]].concat(), "bytes, which isn't the size")]
// a key file that doesn't have the size of one isn't read
fn a_key_file_of_another_size_is_not_read(#[case] other: Vec<u8>, #[case] says: &str) -> Result<()> {
    let with = |keys: Vec<Vec<u8>>| -> Result<_> {
        let mut be = TestBackend::new(config(), [])?;
        for (n, key) in keys.into_iter().enumerate() {
            be.add_key(Id::new([u8::try_from(n)?; 32]), key)?;
        }
        open(be)
    };
    let (opened, read, _) = with(vec![other])?;
    let (text, wrong_password) = opened.unwrap_err();
    assert!(!wrong_password && text.contains(says), "{text}");
    assert!(read.is_empty(), "{read:?}");
    Ok(())
}

#[rstest]
#[case::wrong_password(vec![other_key()], &[], true)]
#[case::damaged_config(vec![key()], &["1 key file(s) it opens, but whose key doesn't decrypt the config"], false)]
// (both: either can be the one that matters)
#[case::another_unusable(
    vec![NOT_A_KEY.to_vec(), key()],
    &["1 key file(s) it opens, but whose", "1 key file(s) that can't be read or used", "Couldn't deserialize"],
    false
)]
#[case::wrong_password_and_unusable(
    vec![other_key(), NOT_A_KEY.to_vec()],
    &["1 key file(s) it doesn't open, 1 key file(s) that can't be read or used", "Couldn't deserialize"],
    false
)]
#[case::excessive_scrypt(vec![key_with("p", 1 << 20)], &["1 key file(s) that can't be read or used", "supported limits"], false)]
// (scrypt reads the salt once for each block it makes: a long one is work that N, r and p don't show)
#[case::long_salt(vec![key_with("salt", "A".repeat(176))], &["1 key file(s) that can't be read or used", "too long"], false)]
// (128 bytes)
#[case::longest_salt(vec![key_with("salt", "A".repeat(171) + "=")], &[], true)]
// what the error says when no key opens the repository: a wrong password only if nothing else is wrong
fn an_open_that_fails_says_why(#[case] keys: Vec<Vec<u8>>, #[case] says: &[&str], #[case] password: bool) -> Result<()> {
    let be = TestBackend::new(vec![7; 200], keys)?;
    let (text, wrong_password) = open(be)?.0.unwrap_err();
    assert_eq!(wrong_password, password, "{text}");
    for part in says {
        assert!(text.contains(part), "no `{part}` in {text}");
    }
    Ok(())
}

#[test]
// an error of the config that no other key would change is the open's error, and no other key is tried
fn a_config_that_cannot_be_used_ends_the_search() -> Result<()> {
    let keys = || [key(), key()];
    let mut unreadable = TestBackend::new(config(), keys())?;
    unreadable.unreadable.push((FileType::Config, CONFIG));
    for (be, says) in [(unreadable, "the storage failed"), (TestBackend::new(vec![7; 3], keys())?, "too short")] {
        let (opened, read, configs) = open(be)?;
        let (text, wrong_password) = opened.unwrap_err();
        assert!(!wrong_password && text.contains(says), "{text}");
        assert_eq!((read, configs), (vec![0], 1));
    }
    Ok(())
}

#[test]
// a key file whose content isn't what it is named after is damaged, not a wrong password, and isn't tried: here its key
// would open the repository
fn a_key_file_that_does_not_match_its_name_is_not_used() -> Result<()> {
    let mut be = TestBackend::new(config(), [])?;
    be.add_key(Id::new([0; 32]), key())?;
    let (opened, _, configs) = open(be)?;
    let (text, wrong_password) = opened.unwrap_err();
    assert!(!wrong_password && text.contains("1 key file(s) that can't be read or used") && text.contains("is damaged"), "{text}");
    assert_eq!(configs, 0);
    Ok(())
}

#[rstest]
// (the first two each ask for the most work one key file may, 2^32, and together for all that the costly ones may; the
//  others for next to none)
#[case::named_by_their_content(true)]
#[case::named_to_be_listed_first(false)]
// whoever can add files to the storage can't lock the password out with junk key files listed before the real one
fn junk_keys_do_not_keep_the_real_one_from_being_tried(#[case] by_content: bool) -> Result<()> {
    let cheap = key_with("N", 2);
    let junk: Vec<_> = [vec![key_with("p", 32); 2], vec![cheap; 64], vec![NOT_A_KEY.to_vec(); 64]].concat();
    let real = junk.len();
    let mut be = TestBackend::new(config(), [])?;
    for (n, key) in junk.into_iter().enumerate() {
        let n = u8::try_from(n)?;
        let (id, key) = if by_content { named(n, key) } else { (Id::new([n; 32]), key) };
        be.add_key(id, key)?;
    }
    let (id, key) = named(u8::try_from(real)?, key());
    be.add_key(id, key)?;
    assert_eq!(open(be)?.0, Ok(real));
    Ok(())
}

#[test]
// the key file that is named is tried first, wherever it is listed, and no other is read; one that isn't there, or that
// doesn't open the repository, changes nothing but the order
fn the_named_key_file_is_tried_first() -> Result<()> {
    let keys = || vec![other_key(), NOT_A_KEY.to_vec(), [other_key(), b" ".to_vec()].concat(), key()];
    for (named, reads) in [(Some(3), vec![3]), (Some(2), vec![2, 0, 1, 3]), (Some(9), vec![0, 1, 2, 3]), (None, vec![0, 1, 2, 3])] {
        let be = Arc::new(TestBackend::new(config(), keys())?);
        let first = named.map(|n| KeyId::from(be.keys.get(n).copied().unwrap_or_default()));
        let repo = Repository::new(&RepositoryOptions::default(), &RepositoryBackends::new(be.clone(), None))?;
        let repo = repo.open_beginning_with(&Credentials::password("test"), first.as_ref())?;
        assert_eq!(repo.key_id().unwrap(), KeyId::from(be.keys[3]), "{named:?}");
        let read: Vec<_> = be.read.lock().unwrap().iter().filter(|(tpe, _)| *tpe == FileType::Key)
            .map(|(_, id)| be.keys.iter().position(|key| key == id).unwrap()).collect();
        assert_eq!(read, reads, "{named:?}");
    }
    Ok(())
}

#[test]
// key files whose parameters are refused (these ask for more memory than is allowed) don't stop the search
fn refused_keys_are_passed_over() -> Result<()> {
    let keys = vec![costly_key(24); 9].into_iter().chain([key()]);
    assert_eq!(open(TestBackend::new(config(), keys)?)?.0, Ok(9));
    Ok(())
}

/// The lines logged by this test binary
static LOGGED: Mutex<Vec<String>> = Mutex::new(Vec::new());

struct Logger;
impl log::Log for Logger {
    fn enabled(&self, _: &log::Metadata<'_>) -> bool {
        true
    }
    fn log(&self, record: &log::Record<'_>) {
        LOGGED.lock().unwrap().push(format!("{} {}", record.level(), record.args()));
    }
    fn flush(&self) {}
}

#[test]
// a key file that is passed over is warned about by its id and what is wrong, not with the text of the storage's error
// or the file's content
fn a_warning_does_not_quote_an_error() -> Result<()> {
    log::set_logger(&Logger).unwrap();
    log::set_max_level(log::LevelFilter::Trace);
    let odd = br#"{"kdf":"QUOTED-CONTENT","N":"QUOTED-CONTENT"}"#.to_vec();
    let be = TestBackend::new(config(), [other_key(), odd, costly_key(24), key()])?.unreadable_keys([0]);
    let warned: Vec<_> = be.keys[..3].iter().map(|id| format!("WARN key file {id} is passed over: ")).collect();
    assert_eq!(open(be)?.0, Ok(3));
    let logged = LOGGED.lock().unwrap();
    for (start, what) in warned.iter().zip(["it can't be read", "it isn't a key file", "its scrypt parameters aren't supported"]) {
        assert!(logged.contains(&format!("{start}{what}")), "{start}{what}: {logged:?}");
    }
    assert!(!logged.iter().any(|line| line.contains("the storage failed") || line.contains("QUOTED")), "{logged:?}");
    Ok(())
}

fn add_to_be(be: &impl WriteBackend, tpe: FileType, file: &str) -> Result<()> {
    let mut bytes = Vec::new();
    _ = File::open(file)?.read_to_end(&mut bytes)?;
    add_bytes_to_be(be, tpe, bytes)
}

fn add_bytes_to_be(be: &impl WriteBackend, tpe: FileType, bytes: Vec<u8>) -> Result<()> {
    let id = Id::new(Sha256::digest(&bytes).into());
    be.write_bytes(tpe, &id, true, bytes.into())?;
    Ok(())
}
