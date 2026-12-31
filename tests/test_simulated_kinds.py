"""Records of the low- and high-frequency parts of a hybrid simulation (schema version 4)."""

import numpy as np
import pandas as pd
import pytest

from imdb import IMDB, schema

PERIODS = [0.1, 1.0]


def _one_site_db(path):
    db = IMDB.create(path, periods=PERIODS, components=("geom", "rotd50"))
    db.add_events(pd.DataFrame({"event_id": ["e1"]}))
    db.add_realisations(pd.DataFrame({"rel_id": ["r1"], "event_id": ["e1"]}))
    db.add_sites(pd.DataFrame({"site_id": ["s1"], "lat": [-43.5], "lon": [172.6]}))
    return db


def _band_records(db):
    kinds = list(schema.SIMULATED_KINDS)
    db.add_records(
        pd.DataFrame(
            {
                "rel_id": "r1",
                "site_id": "s1",
                "component": "rotd50",
                "kind": kinds,
                "PGA": [0.3, 0.1, 0.25],
            }
        ),
        pSA=np.array([[0.5, 0.2], [0.1, 0.2], [0.5, 0.01]], dtype=np.float32),
    )


def test_simulated_kinds_are_record_kinds():
    assert set(schema.SIMULATED_KINDS) < set(schema.RECORD_KINDS)
    assert "3" in schema.READ_COMPATIBLE_SCHEMA_VERSIONS


def test_band_records_round_trip_and_stay_apart(tmp_path):
    with _one_site_db(tmp_path / "bands.duckdb") as db:
        _band_records(db)
        records = db.get_records()
        assert sorted(records["kind"]) == sorted(schema.SIMULATED_KINDS)

        # kind="simulated" is still one motion per site and component: the broadband
        broadband = db.get_scalars(ims=["PGA"], kind="simulated")
        assert broadband["PGA"].tolist() == [pytest.approx(0.3)]
        lf = db.get_psa(kind="simulated_lf")
        assert lf.iloc[0].tolist() == pytest.approx([0.1, 0.2])
        hf = db.get_scalars(ims=["PGA"], kind="simulated_hf")
        assert hf["PGA"].tolist() == [pytest.approx(0.25)]
        assert db.validate() == []


def test_unknown_kind_is_rejected(tmp_path):
    with (
        _one_site_db(tmp_path / "bad.duckdb") as db,
        pytest.raises(ValueError, match="kinds not in the schema"),
    ):
        db.add_records(
            pd.DataFrame(
                {
                    "rel_id": ["r1"],
                    "site_id": ["s1"],
                    "component": ["geom"],
                    "kind": ["simulated_bb"],
                    "PGA": [0.1],
                }
            )
        )


def test_sigma_on_band_record_fails_validation(tmp_path):
    with _one_site_db(tmp_path / "sigma.duckdb") as db:
        db.add_records(
            pd.DataFrame(
                {
                    "rel_id": ["r1"],
                    "site_id": ["s1"],
                    "component": ["geom"],
                    "kind": ["simulated_lf"],
                    "PGA": [0.1],
                    "PGA_sigma": [0.5],
                }
            )
        )
        assert any("scalars_ims.PGA_sigma" in p for p in db.validate())


@pytest.fixture
def v3_database(tmp_path, monkeypatch):
    """A database built with the version 3 schema, before the band kinds."""
    path = tmp_path / "v3.duckdb"
    with monkeypatch.context() as patch:
        patch.setattr(schema, "SCHEMA_VERSION", "3")
        patch.setattr(
            schema,
            "DDL",
            schema.DDL.replace(
                "'simulated', 'simulated_lf', 'simulated_hf', 'gmm', 'observed'",
                "'simulated', 'gmm', 'observed'",
            ),
        )
        with _one_site_db(path) as db:
            db.add_records(
                pd.DataFrame(
                    {
                        "rel_id": ["r1"],
                        "site_id": ["s1"],
                        "component": ["rotd50"],
                        "kind": ["simulated"],
                        "PGA": [0.3],
                    }
                )
            )
    return path


def test_v3_database_reads_and_merges_into_v4(v3_database, tmp_path):
    with IMDB(v3_database) as reader:
        assert reader.db_meta["schema_version"] == "3"
        assert reader.get_records()["kind"].tolist() == ["simulated"]
        assert reader.validate() == []

    with pytest.raises(RuntimeError, match="schema version"):
        IMDB(v3_database, read_only=False).open()

    target = IMDB.create(
        tmp_path / "target.duckdb", periods=PERIODS, components=("geom", "rotd50")
    )
    with target, IMDB(v3_database) as other:
        target.merge_from(other)
        assert target.get_scalars(ims=["PGA"], kind="simulated")["PGA"].tolist() == [
            pytest.approx(0.3)
        ]
        assert target.get_records()["kind"].tolist() == ["simulated"]
        assert target.validate() == []
