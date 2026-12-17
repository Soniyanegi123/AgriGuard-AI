-- AgriGuard AI SQLite Schema
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_filename TEXT NOT NULL,
    plant_name TEXT NOT NULL,
    predicted_disease TEXT NOT NULL,
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 100.0),
    health_status TEXT NOT NULL,
    is_uncertain INTEGER NOT NULL DEFAULT 0,
    raw_class_name TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_predictions_health_status ON predictions (health_status);
CREATE INDEX IF NOT EXISTS idx_predictions_disease ON predictions (predicted_disease);
