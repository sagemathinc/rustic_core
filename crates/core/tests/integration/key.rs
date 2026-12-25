use std::collections::HashMap;

use rustic_core::{
    Credentials, KeyOptions,
    repofile::{KeyFile, KeyId},
};

use super::{RepoOpen, set_up_repo};
use anyhow::Result;
use rstest::rstest;

#[rstest]
fn test_key_commands(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let repo = set_up_repo?;
    // add key
    let opts = KeyOptions::default();
    let key_id = repo.add_key("test", &opts)?;
    // re-open with password
    let repo = repo.open(&Credentials::password("test"))?;

    let key_id_repo = repo.key_id();
    assert_eq!(Some(key_id), *key_id_repo);

    // we should have just a single key now
    let keys: Vec<KeyId> = repo.list()?.collect();
    assert_eq!(&keys, &[key_id]);

    // add key
    let opts = KeyOptions::default()
        .hostname("my_host".to_string())
        .username("my_user".to_string())
        .with_created(true);
    let key_id2 = repo.add_key("my_pass", &opts)?;
    assert_ne!(key_id, key_id2);

    // check if we have the correct 2 keys
    let keys: HashMap<_, KeyFile> = repo.stream_files()?.filter_map(Result::ok).collect();
    assert_eq!(keys.len(), 2);
    assert!(keys.contains_key(&key_id));
    let keyfile2 = keys.get(&key_id2).unwrap();
    assert_eq!(keyfile2.hostname, Some("my_host".to_string()));
    assert_eq!(keyfile2.username, Some("my_user".to_string()));
    assert!(keyfile2.created.is_some());

    // try to find the second key by string
    let found_ids: Vec<KeyId> = repo.find_ids(&[key_id2.to_string()])?.collect();
    assert_eq!(found_ids, &[key_id2]);
    let found_keys: Vec<KeyFile> = repo
        .stream_files_list::<KeyFile>(found_ids)?
        .map(|item| item.unwrap().1)
        .collect();
    assert_eq!(found_keys.len(), 1);
    assert_eq!(&found_keys[0], keyfile2);

    // try to remove the used repository key - which should fail
    assert!(repo.delete_key(&key_id).is_err());

    // try to remove the added key
    repo.delete_key(&key_id2)?;

    // we should have just a single key now
    let keys: Vec<KeyId> = repo.list()?.collect();
    assert_eq!(&keys, &[key_id]);

    Ok(())
}

/// `sb cloud`: a repository holding a second key the password also opens, one wrapping another master key (two inits
/// at once on a new repository each wrote a key, and the config of one of them won), opens with the key the config was
/// sealed with, whichever key is listed first.
#[test]
fn a_stray_key_the_password_opens_never_decides_the_master_key() -> Result<()> {
    use std::sync::Arc;

    use rustic_core::{
        ConfigOptions, FileType, Id, ReadBackend, Repository, RepositoryBackends, RepositoryOptions, WriteBackend,
    };
    use rustic_testing::backend::in_memory_backend::InMemoryBackend;
    use sha2::{Digest, Sha256};

    let pw = Credentials::password("same-password");
    // (two repositories with the same password: their keys wrap different master keys)
    let ours = Arc::new(InMemoryBackend::new());
    let theirs = Arc::new(InMemoryBackend::new());
    let opts = RepositoryOptions::default();
    let mine = Repository::new(&opts, &RepositoryBackends::new(ours.clone(), None))?
        .init(&pw, &KeyOptions::default(), &ConfigOptions::default())?;
    let config_id = *mine.config().id;
    let _ = Repository::new(&opts, &RepositoryBackends::new(theirs.clone(), None))?
        .init(&pw, &KeyOptions::default(), &ConfigOptions::default())?;
    let stray = theirs.read_full(FileType::Key, &theirs.list(FileType::Key)?[0])?;
    let own = ours.list(FileType::Key)?[0];
    // (the stray key listed first, then last: neither order may change which master key opens the repository. A key file
    //  is named by its content's hash, so spaces are added, which JSON allows, until that sorts as wanted)
    for first in [true, false] {
        let mut stray = stray.to_vec();
        let id = loop {
            let id = Id::new(Sha256::digest(&stray).into());
            if (id < own) == first {
                break id;
            }
            stray.push(b' ');
        };
        ours.write_bytes(FileType::Key, &id, false, stray.into())?;
        let repo = Repository::new(&opts, &RepositoryBackends::new(ours.clone(), None))?.open(&pw)?;
        assert_eq!(*repo.config().id, config_id, "stray key listed first: {first}");
        ours.remove(FileType::Key, &id, false)?;
    }
    Ok(())
}
