mod api;
mod indexer;
mod watcher;

use crate::indexer::UserIndexerManager;
use crate::watcher::{start_periodic_reindex, MultiUserFileWatcher};
use actix_web::{web, App, HttpServer};
use anyhow::Result;
use std::path::PathBuf;
use std::sync::Arc;
use std::env;

const REINDEX_INTERVAL_SECS: u64 = 600;

#[actix_web::main]
async fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let args: Vec<String> = env::args().collect();

    let base_home = if args.len() > 1 {
        PathBuf::from(&args[1])
    } else {
        dirs::home_dir().unwrap_or_else(|| PathBuf::from("/home"))
    };

    let base_index_dir = if args.len() > 2 {
        PathBuf::from(&args[2])
    } else {
        dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("/home"))
            .join(".file-indexer")
    };

    let bind_addr = if args.len() > 3 {
        args[3].clone()
    } else {
        "127.0.0.1:8080".to_string()
    };

    let default_users: Vec<String> = if args.len() > 4 {
        args[4].split(',').map(|s| s.trim().to_string()).collect()
    } else {
        vec![whoami::username()]
    };

    log::info!("Base home directory: {:?}", base_home);
    log::info!("Base index directory: {:?}", base_index_dir);
    log::info!("Bind address: {}", bind_addr);
    log::info!("Initial users: {:?}", default_users);

    let manager = Arc::new(UserIndexerManager::new(base_home.clone(), base_index_dir)?);

    for user in &default_users {
        let indexer = manager.get_or_create(user)?;
        let watch_dir = &indexer.watch_dir;
        if !watch_dir.exists() {
            std::fs::create_dir_all(watch_dir)?;
            log::info!("[{}] Created watch directory: {:?}", user, watch_dir);
        }
    }

    log::info!("Starting initial full index for all users in background...");
    for indexer in manager.all_indexers() {
        let indexer_clone = indexer.clone();
        tokio::spawn(async move {
            tokio::task::spawn_blocking(move || {
                if let Err(e) = indexer_clone.reindex_all() {
                    log::error!("[{}] Initial reindex failed: {}", indexer_clone.user_id, e);
                }
            })
            .await
            .ok();
        });
    }

    let manager_for_watcher = manager.clone();
    tokio::spawn(async move {
        let watcher = MultiUserFileWatcher::new(manager_for_watcher);
        if let Err(e) = watcher.start().await {
            log::error!("Multi-user file watcher error: {}", e);
        }
    });

    let manager_for_reindex = manager.clone();
    tokio::spawn(async move {
        start_periodic_reindex(manager_for_reindex, REINDEX_INTERVAL_SECS).await;
    });

    log::info!("Starting HTTP server on {}", bind_addr);

    HttpServer::new(move || {
        App::new()
            .app_data(web::Data::new(manager.clone()))
            .configure(api::configure)
    })
    .bind(&bind_addr)?
    .run()
    .await?;

    Ok(())
}
