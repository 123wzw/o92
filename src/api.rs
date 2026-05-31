use crate::indexer::{IndexStatus, SearchResult, UserIndexerManager};
use actix_web::{get, web, HttpRequest, HttpResponse, Responder};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

fn extract_user_id(req: &HttpRequest) -> String {
    if let Some(header_val) = req.headers().get("X-User-ID") {
        if let Ok(s) = header_val.to_str() {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }

    if let Some(query) = req.uri().query() {
        for pair in query.split('&') {
            if let Some((key, val)) = pair.split_once('=') {
                if key == "user_id" && !val.is_empty() {
                    return val.to_string();
                }
            }
        }
    }

    whoami::username()
}

#[derive(Debug, Deserialize)]
pub struct SearchQuery {
    q: String,
    #[serde(default = "default_limit")]
    limit: usize,
}

fn default_limit() -> usize {
    10
}

#[derive(Debug, Serialize)]
pub struct SearchResponse {
    results: Vec<SearchResult>,
    total: usize,
    query: String,
    user_id: String,
}

#[derive(Debug, Serialize)]
pub struct ErrorResponse {
    error: String,
}

#[derive(Debug, Serialize)]
pub struct StatusResponse {
    user_id: String,
    #[serde(flatten)]
    status: IndexStatus,
}

#[get("/search")]
async fn search(
    req: HttpRequest,
    query: web::Query<SearchQuery>,
    manager: web::Data<Arc<UserIndexerManager>>,
) -> impl Responder {
    let user_id = extract_user_id(&req);
    let q = query.q.trim();

    if q.is_empty() {
        return HttpResponse::BadRequest().json(ErrorResponse {
            error: "Query parameter 'q' is required".to_string(),
        });
    }

    let indexer = match manager.get_or_create(&user_id) {
        Ok(i) => i,
        Err(e) => {
            log::error!("[{}] Failed to get indexer: {}", user_id, e);
            return HttpResponse::InternalServerError().json(ErrorResponse {
                error: format!("Failed to initialize user index: {}", e),
            });
        }
    };

    let limit = query.limit.min(100);
    let query_str = q.to_string();
    let user_id_clone = user_id.clone();

    let result =
        tokio::task::spawn_blocking(move || indexer.search(&query_str, limit)).await;

    match result {
        Ok(Ok(results)) => {
            let total = results.len();
            HttpResponse::Ok().json(SearchResponse {
                results,
                total,
                query: q.to_string(),
                user_id: user_id_clone,
            })
        }
        Ok(Err(e)) => {
            log::error!("[{}] Search error: {}", user_id, e);
            HttpResponse::InternalServerError().json(ErrorResponse {
                error: format!("Search failed: {}", e),
            })
        }
        Err(e) => {
            log::error!("[{}] Task error: {}", user_id, e);
            HttpResponse::InternalServerError().json(ErrorResponse {
                error: "Internal server error".to_string(),
            })
        }
    }
}

#[get("/status")]
async fn status(req: HttpRequest, manager: web::Data<Arc<UserIndexerManager>>) -> impl Responder {
    let user_id = extract_user_id(&req);

    let indexer = match manager.get_or_create(&user_id) {
        Ok(i) => i,
        Err(e) => {
            log::error!("[{}] Failed to get indexer for status: {}", user_id, e);
            return HttpResponse::InternalServerError().json(ErrorResponse {
                error: format!("Failed to initialize user index: {}", e),
            });
        }
    };

    let status = tokio::task::spawn_blocking(move || indexer.get_status()).await;

    match status {
        Ok(s) => HttpResponse::Ok().json(StatusResponse {
            user_id,
            status: s,
        }),
        Err(e) => {
            log::error!("[{}] Status error: {}", user_id, e);
            HttpResponse::InternalServerError().json(ErrorResponse {
                error: "Failed to get status".to_string(),
            })
        }
    }
}

#[get("/health")]
async fn health() -> impl Responder {
    HttpResponse::Ok().json(serde_json::json!({
        "status": "ok",
        "service": "file-metadata-indexer"
    }))
}

pub fn configure(cfg: &mut web::ServiceConfig) {
    cfg.service(search).service(status).service(health);
}
