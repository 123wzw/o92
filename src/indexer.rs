use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use lru::LruCache;
use ndarray::Array1;
use rand::Rng;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;
use tantivy::schema::*;
use tantivy::{doc, Index, IndexReader, IndexWriter, ReloadPolicy};
use walkdir::WalkDir;

const CONTENT_SAMPLE_SIZE: usize = 1024;
pub const BATCH_SIZE: usize = 1000;

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct FileDocument {
    pub path: String,
    pub modified: DateTime<Utc>,
    pub content: String,
    pub file_type: String,
    pub embedding: Option<Vec<f32>>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SearchResult {
    pub path: String,
    pub modified: DateTime<Utc>,
    pub file_type: String,
    pub content_snippet: String,
    pub score: f32,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct IndexStatus {
    pub is_indexing: bool,
    pub total_files: u64,
    pub indexed_files: u64,
    pub progress_percent: f64,
    pub current_batch: u64,
    pub last_reindex: Option<String>,
}

pub struct SharedIndexStatus {
    is_indexing: AtomicBool,
    total_files: AtomicU64,
    indexed_files: AtomicU64,
    current_batch: AtomicU64,
    last_reindex: RwLock<Option<String>>,
}

impl SharedIndexStatus {
    pub fn new() -> Self {
        SharedIndexStatus {
            is_indexing: AtomicBool::new(false),
            total_files: AtomicU64::new(0),
            indexed_files: AtomicU64::new(0),
            current_batch: AtomicU64::new(0),
            last_reindex: RwLock::new(None),
        }
    }

    pub fn snapshot(&self) -> IndexStatus {
        let total = self.total_files.load(Ordering::Relaxed);
        let indexed = self.indexed_files.load(Ordering::Relaxed);
        let progress = if total > 0 {
            (indexed as f64 / total as f64) * 100.0
        } else {
            0.0
        };
        IndexStatus {
            is_indexing: self.is_indexing.load(Ordering::Relaxed),
            total_files: total,
            indexed_files: indexed,
            progress_percent: progress,
            current_batch: self.current_batch.load(Ordering::Relaxed),
            last_reindex: self.last_reindex.read().unwrap().clone(),
        }
    }

    fn reset(&self, total: u64) {
        self.is_indexing.store(true, Ordering::Relaxed);
        self.total_files.store(total, Ordering::Relaxed);
        self.indexed_files.store(0, Ordering::Relaxed);
        self.current_batch.store(0, Ordering::Relaxed);
    }

    fn add_indexed(&self, count: u64) {
        self.indexed_files.fetch_add(count, Ordering::Relaxed);
    }

    fn set_batch(&self, batch: u64) {
        self.current_batch.store(batch, Ordering::Relaxed);
    }

    fn finish(&self) {
        self.is_indexing.store(false, Ordering::Relaxed);
        let mut last = self.last_reindex.write().unwrap();
        *last = Some(Utc::now().to_rfc3339());
    }
}

pub struct SemanticEmbedding {
    vocab: HashMap<String, Array1<f32>>,
    cache: Mutex<LruCache<String, Vec<f32>>>,
    dim: usize,
}

impl SemanticEmbedding {
    pub fn new() -> Self {
        let mut vocab = HashMap::new();
        let common_words = vec![
            "document", "file", "text", "data", "code", "image", "photo", "video",
            "report", "notes", "meeting", "project", "work", "home", "personal",
            "important", "backup", "archive", "temp", "download",
        ];
        let mut rng = rand::thread_rng();
        for word in common_words {
            let vec: Vec<f32> = (0..100).map(|_| rng.gen_range(-1.0..1.0)).collect();
            vocab.insert(word.to_string(), Array1::from_vec(vec));
        }
        SemanticEmbedding {
            vocab,
            cache: Mutex::new(LruCache::new(NonZeroUsize::new(1000).unwrap())),
            dim: 100,
        }
    }

    pub fn embed(&self, text: &str) -> Vec<f32> {
        let mut cache = self.cache.lock().unwrap();
        if let Some(emb) = cache.get(text) {
            return emb.clone();
        }
        let tokens: Vec<&str> = text
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|s| !s.is_empty())
            .collect();
        let mut result = Array1::zeros(self.dim);
        let mut count = 0;
        for token in tokens {
            if let Some(vec) = self.vocab.get(token) {
                result += vec;
                count += 1;
            } else {
                let mut rng = rand::thread_rng();
                let random_vec: Vec<f32> = (0..self.dim).map(|_| rng.gen_range(-0.5..0.5)).collect();
                result += &Array1::from_vec(random_vec);
                count += 1;
            }
        }
        if count > 0 {
            result /= count as f32;
        }
        let norm = result.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            result.mapv_inplace(|x| x / norm);
        }
        let emb = result.to_vec();
        cache.put(text.to_string(), emb.clone());
        emb
    }

    pub fn similarity(&self, a: &[f32], b: &[f32]) -> f32 {
        if a.len() != b.len() || a.is_empty() {
            return 0.0;
        }
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }
}

pub struct FileIndexer {
    schema: Schema,
    index: Index,
    writer: Mutex<IndexWriter>,
    reader: IndexReader,
    path_field: Field,
    modified_field: Field,
    content_field: Field,
    file_type_field: Field,
    embedding_field: Field,
    db: Mutex<Connection>,
    embedding: SemanticEmbedding,
    pub watch_dir: PathBuf,
    pub status: SharedIndexStatus,
    pub user_id: String,
}

impl FileIndexer {
    pub fn for_user(user_id: &str, base_home: &Path, base_index_dir: &Path) -> Result<Self> {
        let watch_dir = base_home.join(user_id).join("documents");
        let user_index_dir = base_index_dir.join(format!("index_{}", user_id));
        fs::create_dir_all(&watch_dir).ok();
        fs::create_dir_all(&user_index_dir).context("Failed to create user index directory")?;

        let mut schema_builder = Schema::builder();
        let path_field = schema_builder.add_text_field("path", TEXT | STORED);
        let modified_field = schema_builder.add_date_field("modified", STORED);
        let content_field = schema_builder.add_text_field("content", TEXT | STORED);
        let file_type_field = schema_builder.add_text_field("file_type", TEXT | STORED);
        let embedding_field = schema_builder.add_bytes_field("embedding", STORED);

        let schema = schema_builder.build();

        let index = if user_index_dir.join("meta.json").exists() {
            Index::open_in_dir(&user_index_dir)?
        } else {
            Index::create_in_dir(&user_index_dir, schema.clone())?
        };

        let writer = Mutex::new(index.writer(150_000_000)?);
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::OnCommit)
            .try_into()?;

        let db_path = user_index_dir.join(format!("index_{}.db", user_id));
        let db = Mutex::new(Connection::open(db_path)?);

        {
            let db = db.lock().unwrap();
            db.execute_batch(
                "PRAGMA journal_mode=WAL;
                 PRAGMA synchronous=NORMAL;
                 PRAGMA cache_size=10000;
                 CREATE TABLE IF NOT EXISTS files (
                     path TEXT PRIMARY KEY,
                     modified TEXT NOT NULL,
                     file_type TEXT,
                     indexed_at TEXT NOT NULL
                 )",
            )?;
        }

        Ok(FileIndexer {
            schema,
            index,
            writer,
            reader,
            path_field,
            modified_field,
            content_field,
            file_type_field,
            embedding_field,
            db,
            embedding: SemanticEmbedding::new(),
            watch_dir,
            status: SharedIndexStatus::new(),
            user_id: user_id.to_string(),
        })
    }

    pub fn extract_metadata(&self, path: &Path) -> Result<FileDocument> {
        let metadata = fs::metadata(path)?;
        let modified = DateTime::from(metadata.modified()?);
        let content = fs::read(path)
            .map(|bytes| {
                let sample = bytes.iter().take(CONTENT_SAMPLE_SIZE).cloned().collect::<Vec<_>>();
                String::from_utf8_lossy(&sample).to_string()
            })
            .unwrap_or_default();
        let file_type = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();
        let embedding = self.embedding.embed(&content);
        Ok(FileDocument {
            path: path.to_string_lossy().to_string(),
            modified,
            content,
            file_type,
            embedding: Some(embedding),
        })
    }

    fn add_document_to_writer(&self, doc: &FileDocument) -> Result<()> {
        let mut writer = self.writer.lock().unwrap();
        let path_str = doc.path.clone();
        let term = Term::from_field_text(self.path_field, &path_str);
        writer.delete_term(term);
        let tantivy_dt = tantivy::DateTime::from_timestamp_millis(doc.modified.timestamp_millis());
        let embedding_bytes = doc
            .embedding
            .as_ref()
            .map(|e| bytemuck::cast_slice(e).to_vec())
            .unwrap_or_default();
        writer.add_document(doc!(
            self.path_field => doc.path.clone(),
            self.modified_field => tantivy_dt,
            self.content_field => doc.content.clone(),
            self.file_type_field => doc.file_type.clone(),
            self.embedding_field => embedding_bytes,
        ))?;
        Ok(())
    }

    fn upsert_db(&self, doc: &FileDocument) -> Result<()> {
        let db = self.db.lock().unwrap();
        db.execute(
            "INSERT OR REPLACE INTO files (path, modified, file_type, indexed_at)
             VALUES (?1, ?2, ?3, ?4)",
            params![
                doc.path,
                doc.modified.to_rfc3339(),
                doc.file_type,
                Utc::now().to_rfc3339(),
            ],
        )?;
        Ok(())
    }

    fn batch_upsert_db(&self, docs: &[FileDocument]) -> Result<()> {
        let db = self.db.lock().unwrap();
        let tx = db.unchecked_transaction()?;
        for doc in docs {
            tx.execute(
                "INSERT OR REPLACE INTO files (path, modified, file_type, indexed_at)
                 VALUES (?1, ?2, ?3, ?4)",
                params![
                    doc.path,
                    doc.modified.to_rfc3339(),
                    doc.file_type,
                    Utc::now().to_rfc3339(),
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn commit_and_reload(&self) -> Result<()> {
        self.writer.lock().unwrap().commit()?;
        self.reader.reload()?;
        Ok(())
    }

    pub fn add_file(&self, path: &Path) -> Result<()> {
        if !path.is_file() {
            return Ok(());
        }
        let doc = self.extract_metadata(path)?;
        self.add_document_to_writer(&doc)?;
        self.commit_and_reload()?;
        self.upsert_db(&doc)?;
        Ok(())
    }

    pub fn add_file_buffered(&self, path: &Path) -> Result<()> {
        if !path.is_file() {
            return Ok(());
        }
        let doc = self.extract_metadata(path)?;
        self.add_document_to_writer(&doc)?;
        Ok(())
    }

    pub fn remove_file(&self, path: &Path) -> Result<()> {
        let path_str = path.to_string_lossy().to_string();
        let mut writer = self.writer.lock().unwrap();
        let term = Term::from_field_text(self.path_field, &path_str);
        writer.delete_term(term);
        writer.commit()?;
        drop(writer);
        self.reader.reload()?;
        let db = self.db.lock().unwrap();
        db.execute("DELETE FROM files WHERE path = ?1", params![path_str])?;
        Ok(())
    }

    pub fn reindex_all(&self) -> Result<()> {
        log::info!("[{}] Starting full reindex (batched)...", self.user_id);

        let all_paths: Vec<PathBuf> = WalkDir::new(&self.watch_dir)
            .into_iter()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().is_file())
            .map(|e| e.path().to_path_buf())
            .collect();

        let total = all_paths.len() as u64;
        self.status.reset(total);
        log::info!("[{}] Found {} files to index", self.user_id, total);

        {
            let mut writer = self.writer.lock().unwrap();
            writer.delete_all_documents()?;
            writer.commit()?;
        }

        let db = self.db.lock().unwrap();
        db.execute("DELETE FROM files", [])?;
        drop(db);

        let mut batch_docs: Vec<FileDocument> = Vec::with_capacity(BATCH_SIZE);
        let mut indexed = 0u64;
        let batch_num = (total as usize + BATCH_SIZE - 1) / BATCH_SIZE;

        for (i, path) in all_paths.iter().enumerate() {
            match self.extract_metadata(path) {
                Ok(doc) => {
                    if let Err(e) = self.add_document_to_writer(&doc) {
                        log::warn!("[{}] Failed to add doc for {:?}: {}", self.user_id, path, e);
                        continue;
                    }
                    batch_docs.push(doc);
                }
                Err(e) => {
                    log::warn!("[{}] Failed to extract metadata {:?}: {}", self.user_id, path, e);
                    continue;
                }
            }

            if batch_docs.len() >= BATCH_SIZE {
                let current_batch = (i / BATCH_SIZE) as u64 + 1;
                self.status.set_batch(current_batch);

                if let Err(e) = self.writer.lock().unwrap().commit() {
                    log::error!("[{}] Tantivy commit failed at batch {}: {}", self.user_id, current_batch, e);
                }

                if let Err(e) = self.batch_upsert_db(&batch_docs) {
                    log::error!("[{}] SQLite batch upsert failed at batch {}: {}", self.user_id, current_batch, e);
                }

                indexed += batch_docs.len() as u64;
                self.status.add_indexed(batch_docs.len() as u64);
                batch_docs.clear();

                log::info!(
                    "[{}] Batch {}/{}: {}/{} files ({:.1}%)",
                    self.user_id,
                    current_batch,
                    batch_num,
                    indexed,
                    total,
                    (indexed as f64 / total as f64) * 100.0
                );
            }
        }

        if !batch_docs.is_empty() {
            if let Err(e) = self.writer.lock().unwrap().commit() {
                log::error!("[{}] Final tantivy commit failed: {}", self.user_id, e);
            }
            if let Err(e) = self.batch_upsert_db(&batch_docs) {
                log::error!("[{}] Final SQLite batch upsert failed: {}", self.user_id, e);
            }
            indexed += batch_docs.len() as u64;
            self.status.add_indexed(batch_docs.len() as u64);
        }

        self.reader.reload()?;
        self.status.finish();

        log::info!("[{}] Reindex completed. Indexed {} files", self.user_id, indexed);
        Ok(())
    }

    pub fn get_status(&self) -> IndexStatus {
        self.status.snapshot()
    }

    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<SearchResult>> {
        let searcher = self.reader.searcher();
        let query_parser = QueryParser::for_index(
            &self.index,
            vec![self.content_field, self.path_field, self.file_type_field],
        );
        let query_obj = query_parser.parse_query(query)?;
        let top_docs = searcher.search(&query_obj, &TopDocs::with_limit(limit))?;
        let query_embedding = self.embedding.embed(query);
        let mut results: Vec<SearchResult> = Vec::new();
        for (score, doc_address) in top_docs {
            let retrieved_doc = searcher.doc(doc_address)?;
            let path = retrieved_doc
                .get_first(self.path_field)
                .and_then(|v| v.as_text())
                .unwrap_or("")
                .to_string();
            let modified = retrieved_doc
                .get_first(self.modified_field)
                .and_then(|v| v.as_date())
                .map(|d| {
                    let ts = d.into_timestamp_millis();
                    DateTime::from_timestamp_millis(ts).unwrap_or_else(Utc::now)
                })
                .unwrap_or_else(Utc::now);
            let content = retrieved_doc
                .get_first(self.content_field)
                .and_then(|v| v.as_text())
                .unwrap_or("")
                .to_string();
            let file_type = retrieved_doc
                .get_first(self.file_type_field)
                .and_then(|v| v.as_text())
                .unwrap_or("")
                .to_string();
            let embedding_bytes = retrieved_doc
                .get_first(self.embedding_field)
                .and_then(|v| v.as_bytes())
                .unwrap_or(&[]);
            let semantic_score = if embedding_bytes.len() >= 400 {
                let doc_embedding: &[f32] = bytemuck::cast_slice(embedding_bytes);
                self.embedding.similarity(&query_embedding, doc_embedding)
            } else {
                0.0
            };
            let combined_score = (score as f32 * 0.5) + (semantic_score * 0.5);
            results.push(SearchResult {
                path,
                modified,
                file_type,
                content_snippet: content.chars().take(200).collect(),
                score: combined_score,
            });
        }
        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        Ok(results)
    }
}

pub struct UserIndexerManager {
    indexers: RwLock<HashMap<String, Arc<FileIndexer>>>,
    base_home: PathBuf,
    base_index_dir: PathBuf,
}

impl UserIndexerManager {
    pub fn new(base_home: PathBuf, base_index_dir: PathBuf) -> Result<Self> {
        fs::create_dir_all(&base_home).context("Failed to create base home directory")?;
        fs::create_dir_all(&base_index_dir).context("Failed to create base index directory")?;

        Ok(UserIndexerManager {
            indexers: RwLock::new(HashMap::new()),
            base_home,
            base_index_dir,
        })
    }

    pub fn get_or_create(&self, user_id: &str) -> Result<Arc<FileIndexer>> {
        {
            let indexers = self.indexers.read().unwrap();
            if let Some(indexer) = indexers.get(user_id) {
                return Ok(indexer.clone());
            }
        }

        let mut indexers = self.indexers.write().unwrap();
        if let Some(indexer) = indexers.get(user_id) {
            return Ok(indexer.clone());
        }

        let indexer = Arc::new(FileIndexer::for_user(user_id, &self.base_home, &self.base_index_dir)?);
        indexers.insert(user_id.to_string(), indexer.clone());
        Ok(indexer)
    }

    pub fn get(&self, user_id: &str) -> Option<Arc<FileIndexer>> {
        self.indexers.read().unwrap().get(user_id).cloned()
    }

    pub fn all_indexers(&self) -> Vec<Arc<FileIndexer>> {
        self.indexers.read().unwrap().values().cloned().collect()
    }

    pub fn list_users(&self) -> Vec<String> {
        self.indexers.read().unwrap().keys().cloned().collect()
    }

    pub fn base_home(&self) -> &Path {
        &self.base_home
    }

    pub fn base_index_dir(&self) -> &Path {
        &self.base_index_dir
    }
}
