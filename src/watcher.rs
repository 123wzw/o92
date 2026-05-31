use crate::indexer::{FileIndexer, UserIndexerManager, BATCH_SIZE};
use anyhow::Result;
use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;

const DEBOUNCE_DURATION: Duration = Duration::from_millis(500);

pub struct MultiUserFileWatcher {
    manager: Arc<UserIndexerManager>,
}

impl MultiUserFileWatcher {
    pub fn new(manager: Arc<UserIndexerManager>) -> Self {
        MultiUserFileWatcher { manager }
    }

    pub async fn start(&self) -> Result<()> {
        let (tx, mut rx) = mpsc::channel::<(String, Event)>(100);
        let mut watchers: Vec<RecommendedWatcher> = Vec::new();

        for indexer in self.manager.all_indexers() {
            let tx_clone = tx.clone();
            let user_id = indexer.user_id.clone();
            let watch_dir = indexer.watch_dir.clone();

            let mut watcher = RecommendedWatcher::new(
                move |res| {
                    if let Ok(event) = res {
                        let _ = tx_clone.blocking_send((user_id.clone(), event));
                    }
                },
                notify::Config::default(),
            )?;

            watcher.watch(&watch_dir, RecursiveMode::Recursive)?;
            log::info!("[{}] Watching directory: {:?}", user_id, watch_dir);
            watchers.push(watcher);
        }

        std::mem::forget(watchers);

        let mut debounce_timer: Option<tokio::time::Sleep> = None;
        let mut pending_events: Vec<(String, Event)> = Vec::new();

        loop {
            tokio::select! {
                Some((user_id, event)) = rx.recv() => {
                    pending_events.push((user_id, event));
                    debounce_timer = Some(tokio::time::sleep(DEBOUNCE_DURATION));
                }
                _ = async {
                    if let Some(timer) = debounce_timer.as_mut() {
                        timer.await;
                        true
                    } else {
                        std::future::pending::<()>().await;
                        false
                    }
                } => {
                    self.process_events(&pending_events).await?;
                    pending_events.clear();
                    debounce_timer = None;
                }
            }
        }
    }

    async fn process_events(&self, events: &[(String, Event)]) -> Result<()> {
        let mut by_user: std::collections::HashMap<String, Vec<Event>> =
            std::collections::HashMap::new();

        for (user_id, event) in events {
            by_user
                .entry(user_id.clone())
                .or_default()
                .push(event.clone());
        }

        for (user_id, user_events) in by_user {
            let indexer = match self.manager.get(&user_id) {
                Some(i) => i,
                None => continue,
            };
            self.process_user_events(&user_id, &indexer, &user_events)
                .await;
        }

        Ok(())
    }

    async fn process_user_events(&self, user_id: &str, indexer: &Arc<FileIndexer>, events: &[Event]) {
        let remove_paths: Vec<PathBuf> = events
            .iter()
            .flat_map(|e| match &e.kind {
                EventKind::Remove(_) => e.paths.clone(),
                _ => vec![],
            })
            .collect();

        for path in &remove_paths {
            let path_clone = path.clone();
            let indexer_clone = indexer.clone();
            let user_id_clone = user_id.to_string();
            tokio::task::spawn_blocking(move || {
                if let Err(e) = indexer_clone.remove_file(&path_clone) {
                    log::warn!("[{}] Failed to remove file {:?}: {}", user_id_clone, path_clone, e);
                } else {
                    log::info!("[{}] Removed file from index: {:?}", user_id_clone, path_clone);
                }
            })
            .await
            .ok();
        }

        let create_modify_paths: Vec<PathBuf> = events
            .iter()
            .flat_map(|e| match &e.kind {
                EventKind::Create(_) | EventKind::Modify(_) => {
                    e.paths.iter().filter(|p| p.is_file()).cloned().collect()
                }
                _ => vec![],
            })
            .collect();

        if !create_modify_paths.is_empty() {
            for chunk in create_modify_paths.chunks(BATCH_SIZE) {
                let paths: Vec<PathBuf> = chunk.to_vec();
                let indexer_clone = indexer.clone();
                let user_id_clone = user_id.to_string();
                tokio::task::spawn_blocking(move || {
                    for path in &paths {
                        if let Err(e) = indexer_clone.add_file_buffered(path) {
                            log::warn!("[{}] Failed to buffer file {:?}: {}", user_id_clone, path, e);
                        }
                    }
                    if let Err(e) = indexer_clone.commit_and_reload() {
                        log::error!("[{}] Watcher batch commit failed: {}", user_id_clone, e);
                    }
                    log::info!("[{}] Watcher batch committed {} files", user_id_clone, paths.len());
                })
                .await
                .ok();
            }
        }
    }
}

pub async fn start_periodic_reindex(manager: Arc<UserIndexerManager>, interval_secs: u64) {
    let mut interval = tokio::time::interval(Duration::from_secs(interval_secs));

    loop {
        interval.tick().await;

        for indexer in manager.all_indexers() {
            let indexer_clone = indexer.clone();
            tokio::task::spawn_blocking(move || {
                if let Err(e) = indexer_clone.reindex_all() {
                    log::error!("[{}] Periodic reindex failed: {}", indexer_clone.user_id, e);
                }
            })
            .await
            .ok();
        }
    }
}
