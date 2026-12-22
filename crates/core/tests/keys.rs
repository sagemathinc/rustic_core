#![allow(missing_docs)]
use std::{
    fs::File,
    io::Read,
    sync::{Arc, Mutex},
};

use anyhow::Result;
use bytes::Bytes;
use rstest::rstest;
use rustic_core::{
    BytesList, ConfigOptions, Credentials, ErrorKind, FileType, Id, KeyOptions, ReadBackend, Repository,
    RepositoryBackends, RepositoryOptions, RusticError, RusticResult, WriteBackend,
    repofile::KeyId,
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
/// `key1`, whose master key decrypts `config`; `key2` has the same master key and another password.
#[derive(Debug, Default)]
struct TestBackend {
    be: InMemoryBackend,
    unreadable: Vec<(FileType, Id)>,
    read: Mutex<Vec<(FileType, Id)>>,
}

const CONFIG: Id = Id::new([1; 32]);

impl TestBackend {
    /// With the config `config` and the key files `keys`, listed in this order
    fn new(config: Vec<u8>, keys: impl IntoIterator<Item = Vec<u8>>) -> Result<Self> {
        let be = Self::default();
        be.write_bytes(FileType::Config, &CONFIG, false, config.into())?;
        for (n, key) in keys.into_iter().enumerate() {
            be.write_bytes(FileType::Key, &at(n), false, key.into())?;
        }
        Ok(be)
    }

    fn unreadable(mut self, files: impl IntoIterator<Item = (FileType, Id)>) -> Self {
        self.unreadable.extend(files);
        self
    }
}

/// The id of the key file listed at `n`
fn at(n: usize) -> Id {
    Id::new([u8::try_from(n).unwrap(); 32])
}

impl ReadBackend for TestBackend {
    fn location(&self) -> String {
        self.be.location()
    }
    fn list_with_size(&self, tpe: FileType) -> RusticResult<Vec<(Id, u32)>> {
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

/// Opens `be` with the password `test`: the key used, or the error (its text and whether it is the wrong-password
/// error); and the key files and the number of configs read.
fn open(be: TestBackend) -> Result<(Result<KeyId, (String, bool)>, Vec<Id>, usize)> {
    let be = Arc::new(be);
    let repo = Repository::new(&RepositoryOptions::default(), &RepositoryBackends::new(be.clone(), None))?;
    let opened = repo
        .open(&Credentials::password("test"))
        .map(|repo| repo.key_id().unwrap())
        .map_err(|err| (format!("{err} {err:?}"), err.is_incorrect_password()));
    let read = be.read.lock().unwrap();
    let keys = read.iter().filter(|(tpe, _)| *tpe == FileType::Key).map(|(_, id)| *id).collect();
    Ok((opened, keys, read.iter().filter(|(tpe, _)| *tpe == FileType::Config).count()))
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("tests/fixtures/{name}")).unwrap()
}

/// key1 with `field` changed to `value`
fn key1_with(field: &str, value: impl Into<serde_json::Value>) -> Vec<u8> {
    let mut key: serde_json::Value = serde_json::from_slice(&fixture("key1")).unwrap();
    key[field] = value.into();
    serde_json::to_vec(&key).unwrap()
}

/// A key file whose parameters ask for `2^(log_n + 7)` bytes and as much work
fn costly_key(log_n: u32) -> Vec<u8> {
    let mut key: serde_json::Value = serde_json::from_slice(&fixture("key1")).unwrap();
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
#[case::empty(Vec::new())]
#[case::damaged_data(fixture("key-failing"))]
#[case::excessive_scrypt(key1_with("N", 1_u32 << 31))]
#[case::another_password(fixture("key2"))]
#[case::another_master_key(stray_key())]
// whatever is wrong with another key file, a good one opens the repository, listed after it or before it; nothing
// listed after the good one is read, and the config is read once
fn a_good_key_opens_whatever_the_others_are(#[case] other: Vec<u8>) -> Result<()> {
    let keys = [other.clone(), fixture("key1"), other];
    let (opened, keys, configs) = open(TestBackend::new(fixture("config"), keys)?)?;
    assert_eq!((opened, keys, configs), (Ok(KeyId::from(at(1))), vec![at(0), at(1)], 1));
    Ok(())
}

#[test]
// the same for key files that can't be read, unless it is one after the other: then the storage fails
fn a_good_key_opens_after_unreadable_ones() -> Result<()> {
    let key = |n| (FileType::Key, at(n));
    let be = || TestBackend::new(fixture("config"), [fixture("key2"), fixture("key2"), fixture("key2"), fixture("key2"), fixture("key1")]);
    let (opened, ..) = open(be()?.unreadable([key(0), key(1), key(3)]))?;
    assert_eq!(opened, Ok(KeyId::from(at(4))));
    let (opened, read, _) = open(be()?.unreadable([key(1), key(2), key(3)]))?;
    let (text, wrong_password) = opened.unwrap_err();
    assert!(!wrong_password && text.contains("the storage failed") && text.contains("1 key file(s) that were not tried"), "{text}");
    assert_eq!(read, [at(0), at(1), at(2), at(3)]);

    // none can be read: the storage's error itself, and nothing about the password
    let be = TestBackend::new(fixture("config"), [fixture("key1")])?.unreadable([key(0)]);
    let (text, wrong_password) = open(be)?.0.unwrap_err();
    assert!(!wrong_password && text.contains("the storage failed") && !text.contains("password"), "{text}");
    Ok(())
}

#[rstest]
#[case::wrong_password(vec![fixture("key2")], &[], true)]
#[case::damaged_config(vec![fixture("key1")], &["1 key file(s) it opens, but whose key doesn't decrypt the config"], false)]
// (both: either can be the one that matters)
#[case::another_unusable(
    vec![NOT_A_KEY.to_vec(), fixture("key1")],
    &["1 key file(s) it opens, but whose", "1 key file(s) that can't be read or used", "Couldn't deserialize"],
    false
)]
#[case::wrong_password_and_unusable(
    vec![fixture("key2"), NOT_A_KEY.to_vec()],
    &["1 key file(s) it doesn't open, 1 key file(s) that can't be read or used", "Couldn't deserialize"],
    false
)]
// (still a key file and valid base64, but not the content it is named after: not a wrong password)
#[case::damaged_key(vec![key1_with("salt", "AAAA")], &["1 key file(s) that can't be read or used", "is damaged"], false)]
#[case::excessive_scrypt(vec![key1_with("p", 1 << 20)], &["1 key file(s) that can't be read or used", "supported limits"], false)]
// what the error says when no key opens the repository: a wrong password only if nothing else is wrong
fn an_open_that_fails_says_why(#[case] keys: Vec<Vec<u8>>, #[case] says: &[&str], #[case] password: bool) -> Result<()> {
    let be = TestBackend::default();
    be.write_bytes(FileType::Config, &CONFIG, false, vec![7; 200].into())?;
    for key in keys {
        // (named after its content, but for the damaged one)
        let named = if key == key1_with("salt", "AAAA") { fixture("key1") } else { key.clone() };
        be.write_bytes(FileType::Key, &Id::new(Sha256::digest(&named).into()), false, key.into())?;
    }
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
    let keys = || [fixture("key1"), fixture("key1")];
    let unreadable = TestBackend::new(fixture("config"), keys())?.unreadable([(FileType::Config, CONFIG)]);
    for (be, says) in [(unreadable, "the storage failed"), (TestBackend::new(vec![7; 3], keys())?, "too short")] {
        let (opened, read, configs) = open(be)?;
        let (text, wrong_password) = opened.unwrap_err();
        assert!(!wrong_password && text.contains(says), "{text}");
        assert_eq!((read, configs), (vec![at(0)], 1));
    }
    Ok(())
}

#[rstest]
#[case::last_tried(vec![NOT_A_KEY.to_vec(); 63], None)]
#[case::number(vec![NOT_A_KEY.to_vec(); 64], Some(1))]
// (each a quarter of the work an open does in all; they are over the memory limit, so none is really done)
#[case::work(vec![costly_key(24); 4], Some(1))]
// (the last one would be over it, and is passed over: the good key still fits)
#[case::one_too_costly(vec![costly_key(24), costly_key(24), costly_key(24), costly_key(23), costly_key(24)], None)]
// (over the limit for one key file: no work is done, so none is counted)
#[case::refused_work(vec![key1_with("p", 1 << 20); 5], None)]
// the number of key files an open tries and the work it does are limited, and the error says that some weren't tried
fn an_open_tries_a_limited_number_of_keys(#[case] before: Vec<Vec<u8>>, #[case] not_tried: Option<u32>) -> Result<()> {
    let good = at(before.len());
    let keys = before.into_iter().chain([fixture("key1")]);
    match (open(TestBackend::new(fixture("config"), keys)?)?.0, not_tried) {
        (Ok(key), None) => assert_eq!(key, KeyId::from(good)),
        (Err((text, false)), Some(n)) => assert!(text.contains(&format!("{n} key file(s) that were not tried")), "{text}"),
        other => panic!("{other:?}"),
    }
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
