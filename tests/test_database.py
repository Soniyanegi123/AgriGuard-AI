from pathlib import Path

from database.db import (
    clear_predictions,
    delete_prediction,
    get_predictions,
    get_summary_stats,
    init_db,
    save_prediction,
)


def test_database_crud(tmp_path: Path) -> None:
    db_path = tmp_path / "test_agriguard.db"
    init_db(db_path)

    rec_id = save_prediction(
        image_filename="leaf1.jpg",
        plant_name="Tomato",
        predicted_disease="Early Blight",
        confidence=91.45,
        health_status="Disease Detected",
        is_uncertain=False,
        raw_class_name="Tomato___Early_blight",
        db_path=db_path,
    )
    assert rec_id > 0

    rows = get_predictions(db_path=db_path)
    assert len(rows) == 1
    assert rows[0]["plant_name"] == "Tomato"

    stats = get_summary_stats(db_path=db_path)
    assert stats["total_predictions"] == 1
    assert stats["disease_count"] == 1

    assert delete_prediction(rec_id, db_path=db_path) is True
    assert get_predictions(db_path=db_path) == []

    save_prediction("a.png", "Apple", "Healthy", 98.2, "Healthy", db_path=db_path)
    assert clear_predictions(db_path=db_path) == 1
