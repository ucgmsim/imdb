"""Basic tests: the library works for its intended, correct usage."""

import datetime
from importlib import metadata

import ibis
import numpy as np
import pandas as pd
import pytest

from imdb import IMDB, schema
from tests.conftest import COMPONENTS, EVENTS, FREQUENCIES, PERIODS, SITES


def test_create_rejects_existing_path(tmp_path):
    path = tmp_path / "existing.duckdb"
    IMDB.create(path, periods=[]).close()

    with pytest.raises(FileExistsError):
        IMDB.create(path, periods=[])


def test_create_db_meta_cannot_override_reserved_keys(tmp_path):
    path = tmp_path / "reserved.duckdb"
    db = IMDB.create(path, periods=[], db_meta={"schema_version": "stale"})
    assert db.db_meta["schema_version"] == schema.SCHEMA_VERSION
    db.close()


def test_round_trip(db):
    records = db.get_records()
    n = len(EVENTS) * 2 * len(SITES) * len(COMPONENTS)
    assert len(records) == n

    psa = db.get_psa()
    assert list(psa.columns) == [str(p) for p in PERIODS]
    assert (psa.index == records.index).all()

    fas = db.get_fas()
    assert list(fas.columns) == [str(f) for f in FREQUENCIES]

    scalars = db.get_scalars(ims=["PGA", "PGV", "PGD"])
    assert set(scalars.columns) == {"PGA", "PGV", "PGD"}
    assert not scalars.isna().any().any()


def test_filter_by_event(db):
    records = db.get_records(event_ids=["eventA"])
    assert (records["event_id"] == "eventA").all()
    assert len(records) == 2 * len(SITES) * len(COMPONENTS)


def test_validate_clean(db):
    assert db.validate() == []


def test_delete_and_readd(db):
    db.delete_event("eventA")
    assert len(db.get_records(event_ids=["eventA"])) == 0
    assert len(db.get_realisations()) == 2
    assert db.validate() == []
    assert "eventA" not in db.get_events().index

    db.add_events(pd.DataFrame({"event_id": ["eventA"], "magnitude": [6.0]}))
    assert "eventA" in db.get_events().index


def test_gmm_records(db):
    db.add_records(
        pd.DataFrame(
            {
                "rel_id": ["eventA_rel0"],
                "site_id": ["siteA"],
                "component": ["000"],
                "kind": ["gmm"],
                "gmm_key": ["TestGMM2020"],
                "PGA": [0.5],
                "PGA_sigma": [0.6],
            }
        )
    )

    assert db.validate() == []

    gmm_records = db.get_records(kind="gmm")
    assert len(gmm_records) == 1
    assert gmm_records["gmm_key"].iloc[0] == "TestGMM2020"

    scalars = db.get_scalars(ims=["PGA"], sigma=True, kind="gmm")
    assert scalars["PGA"].iloc[0] == 0.5
    assert scalars["PGA_sigma"].iloc[0] == 0.6

    simulated_records = db.get_records(kind="simulated")
    assert (simulated_records["gmm_key"].isna()).all()


def test_schema_version_mismatch_rejected(db):
    path = db.path
    db.close()

    con = ibis.duckdb.connect(path, read_only=False)
    con.raw_sql("UPDATE db_meta SET value = 'stale' WHERE key = 'schema_version'")
    con.disconnect()

    with pytest.raises(RuntimeError, match="schema version"):
        IMDB(path, read_only=True).open()


def test_read_compatible_schema_versions_includes_current_and_v1():
    assert schema.SCHEMA_VERSION in schema.READ_COMPATIBLE_SCHEMA_VERSIONS
    assert "1" in schema.READ_COMPATIBLE_SCHEMA_VERSIONS


def test_read_only_open_accepts_compatible_old_schema_version(db):
    path = db.path
    db.close()

    con = ibis.duckdb.connect(path, read_only=False)
    con.raw_sql("UPDATE db_meta SET value = '1' WHERE key = 'schema_version'")
    con.disconnect()

    with IMDB(path, read_only=True) as reopened:
        assert reopened.db_meta["schema_version"] == "1"
        assert len(reopened.get_events()) == 2


def test_read_write_open_rejects_old_schema_version_even_if_read_compatible(db):
    path = db.path
    db.close()

    con = ibis.duckdb.connect(path, read_only=False)
    con.raw_sql("UPDATE db_meta SET value = '1' WHERE key = 'schema_version'")
    con.disconnect()

    with pytest.raises(RuntimeError, match="schema version"):
        IMDB(path, read_only=False).open()


def test_add_records_rejects_duplicate_within_df(db):
    with pytest.raises(ValueError, match="duplicate"):
        db.add_records(
            pd.DataFrame(
                {
                    "rel_id": ["eventA_rel0", "eventA_rel0"],
                    "site_id": ["siteA", "siteA"],
                    "component": ["000", "000"],
                    "kind": ["observed", "observed"],
                }
            )
        )


def test_add_records_rejects_duplicate_of_existing_record(db):
    with pytest.raises(ValueError, match="already exist"):
        db.add_records(
            pd.DataFrame(
                {
                    "rel_id": ["eventA_rel0"],
                    "site_id": ["siteA"],
                    "component": ["000"],
                    "kind": ["simulated"],
                }
            )
        )


def test_add_site_event_rejects_duplicate_within_df(db):
    with pytest.raises(ValueError, match="duplicate"):
        db.add_site_event(
            pd.DataFrame(
                {
                    "site_id": ["siteA", "siteA"],
                    "event_id": ["eventA", "eventA"],
                    "rrup": [1.0, 1.0],
                }
            )
        )


def test_add_site_event_rejects_duplicate_of_existing_row(db):
    with pytest.raises(ValueError, match="already exist"):
        db.add_site_event(
            pd.DataFrame({"site_id": ["siteA"], "event_id": ["eventA"], "rrup": [1.0]})
        )


def test_validate_catches_sigma_on_non_gmm_record(db):
    db.add_records(
        pd.DataFrame(
            {
                "rel_id": ["eventA_rel0"],
                "site_id": ["siteA"],
                "component": ["000"],
                "kind": ["observed"],
                "PGA": [0.5],
                "PGA_sigma": [0.6],
            }
        )
    )

    problems = db.validate()
    assert any("scalars_ims.PGA_sigma" in p for p in problems)


def test_all_nan_row_not_written_to_psa(db):
    record_int_ids = db.add_records(
        pd.DataFrame(
            {
                "rel_id": ["eventA_rel0", "eventA_rel0"],
                "site_id": ["siteA", "siteB"],
                "component": ["000", "000"],
                "kind": ["observed", "observed"],
            }
        ),
        pSA=np.array([[1.0] * len(PERIODS), [np.nan] * len(PERIODS)]),
    )

    psa = db.get_psa(record_int_ids=list(record_int_ids))
    assert list(psa.index) == [record_int_ids[0]]


def test_get_site_event_filters(db):
    by_event = db.get_site_event(event_ids=["eventA"])
    assert (by_event["event_id"] == "eventA").all()
    assert len(by_event) == len(SITES)

    by_rrup = db.get_site_event(max_rrup=1.5)
    assert (by_rrup["rrup"] <= 1.5).all()
    assert len(by_rrup) == 2


def test_con_raises_when_not_open(tmp_path):
    db = IMDB(tmp_path / "unopened.duckdb")
    with pytest.raises(RuntimeError, match="not open"):
        _ = db.con


def test_context_manager(tmp_path):
    path = tmp_path / "ctx.duckdb"
    with IMDB.create(path, periods=[]) as db:
        assert db.con is not None
    assert db._con is None


def test_add_records_requires_kind_column(db):
    with pytest.raises(ValueError, match="kind"):
        db.add_records(
            pd.DataFrame(
                {
                    "rel_id": ["eventA_rel0"],
                    "site_id": ["siteA"],
                    "component": ["000"],
                }
            )
        )


def test_add_records_rejects_unknown_component(db):
    with pytest.raises(ValueError, match="components not in this database"):
        db.add_records(
            pd.DataFrame(
                {
                    "rel_id": ["eventA_rel0"],
                    "site_id": ["siteA"],
                    "component": ["ver"],
                    "kind": ["observed"],
                }
            )
        )


def test_add_records_rejects_bad_psa_shape(db):
    with pytest.raises(ValueError, match="pSA must have shape"):
        db.add_records(
            pd.DataFrame(
                {
                    "rel_id": ["eventA_rel0"],
                    "site_id": ["siteA"],
                    "component": ["000"],
                    "kind": ["observed"],
                }
            ),
            pSA=np.zeros((2, len(PERIODS))),
        )


def test_add_records_rejects_bad_fas_shape(db):
    with pytest.raises(ValueError, match="FAS must have shape"):
        db.add_records(
            pd.DataFrame(
                {
                    "rel_id": ["eventA_rel0"],
                    "site_id": ["siteA"],
                    "component": ["000"],
                    "kind": ["observed"],
                }
            ),
            FAS=np.zeros((2, len(FREQUENCIES))),
        )


def test_add_records_rejects_wrong_psa_grid_length(db):
    with pytest.raises(ValueError, match="pSA must have shape"):
        db.add_records(
            pd.DataFrame(
                {
                    "rel_id": ["eventA_rel0"],
                    "site_id": ["siteA"],
                    "component": ["000"],
                    "kind": ["observed"],
                }
            ),
            pSA=np.zeros((1, len(PERIODS) - 1)),
        )


def test_add_records_rejects_wrong_fas_grid_length(db):
    with pytest.raises(ValueError, match="FAS must have shape"):
        db.add_records(
            pd.DataFrame(
                {
                    "rel_id": ["eventA_rel0"],
                    "site_id": ["siteA"],
                    "component": ["000"],
                    "kind": ["observed"],
                }
            ),
            FAS=np.zeros((1, len(FREQUENCIES) - 1)),
        )


def test_add_records_rejects_psa_sigma_without_psa(db):
    with pytest.raises(ValueError, match="pSA_sigma must match pSA"):
        db.add_records(
            pd.DataFrame(
                {
                    "rel_id": ["eventA_rel0"],
                    "site_id": ["siteA"],
                    "component": ["000"],
                    "kind": ["observed"],
                }
            ),
            pSA_sigma=np.zeros((1, len(PERIODS))),
        )


def test_add_records_rejects_fas_sigma_without_fas(db):
    with pytest.raises(ValueError, match="FAS_sigma must match FAS"):
        db.add_records(
            pd.DataFrame(
                {
                    "rel_id": ["eventA_rel0"],
                    "site_id": ["siteA"],
                    "component": ["000"],
                    "kind": ["observed"],
                }
            ),
            FAS_sigma=np.zeros((1, len(FREQUENCIES))),
        )


def test_add_records_masks_rotd_sigma(tmp_path):
    db = IMDB.create(tmp_path / "rotd_sigma.duckdb", periods=[], components=("rotd50",))
    db.add_events(pd.DataFrame({"event_id": ["e1"]}))
    db.add_realisations(pd.DataFrame({"rel_id": ["r1"], "event_id": ["e1"]}))
    db.add_sites(pd.DataFrame({"site_id": ["s1"], "lat": [-43.5], "lon": [172.6]}))

    db.add_records(
        pd.DataFrame(
            {
                "rel_id": ["r1"],
                "site_id": ["s1"],
                "component": ["rotd50"],
                "kind": ["gmm"],
                "gmm_key": ["TestGMM2020"],
                "PGA": [0.5],
                "CAV": [1.2],
                "CAV_sigma": [0.3],
            }
        )
    )

    scalars = db.get_scalars(ims=["PGA", "CAV"], sigma=True)
    assert scalars["PGA"].iloc[0] == 0.5
    assert pd.isna(scalars["CAV"].iloc[0])
    assert pd.isna(scalars["CAV_sigma"].iloc[0])
    db.close()


def test_add_records_rolls_back_on_failure(db, monkeypatch):
    def broken_insert(table, data):
        if table == "scalars_ims":
            raise RuntimeError("boom")
        return real_insert(table, data)

    real_insert = db._insert
    monkeypatch.setattr(db, "_insert", broken_insert)

    with pytest.raises(RuntimeError, match="boom"):
        db.add_records(
            pd.DataFrame(
                {
                    "rel_id": ["eventA_rel0"],
                    "site_id": ["siteA"],
                    "component": ["000"],
                    "kind": ["observed"],
                    "PGA": [0.5],
                }
            )
        )

    monkeypatch.undo()
    assert len(db.get_records(rel_ids=["eventA_rel0"], site_ids=["siteA"])) == 2


def test_validate_detects_duplicate_record_int_id(db):
    some_id = db.get_records().index[0]
    db.con.raw_sql(f"INSERT INTO psa_ims (record_int_id, pSA) VALUES ({some_id}, NULL)")
    problems = db.validate()
    assert any("record_int_id is not unique" in p for p in problems)


def test_validate_detects_unknown_foreign_key(db):
    db.con.raw_sql(
        "INSERT INTO records (record_int_id, event_int_id, rel_int_id, site_int_id, "
        "component, kind) VALUES (999999, 999999, 999999, 999999, '000', 'observed')"
    )
    problems = db.validate()
    assert any("unknown event_int_id" in p for p in problems)


def test_validate_detects_orphan_im_row(db):
    db.con.raw_sql("INSERT INTO psa_ims (record_int_id, pSA) VALUES (999999, NULL)")
    problems = db.validate()
    assert any("psa_ims: 1 rows with an unknown record_int_id" in p for p in problems)


def test_validate_detects_bad_gmm_key(db):
    db.add_records(
        pd.DataFrame(
            {
                "rel_id": ["eventA_rel0"],
                "site_id": ["siteA"],
                "component": ["000"],
                "kind": ["observed"],
                "gmm_key": ["shouldnt be set"],
            }
        )
    )
    problems = db.validate()
    assert any("gmm_key inconsistent with kind" in p for p in problems)


def test_get_sites(db):
    sites = db.get_sites()
    assert set(sites.index) == set(SITES)


def test_get_site_event_filters_by_site_ids(db):
    by_site = db.get_site_event(site_ids=["siteA"])
    assert (by_site["site_id"] == "siteA").all()
    assert len(by_site) == len(EVENTS)


def test_get_records_filters(db):
    by_rel = db.get_records(rel_ids=["eventA_rel0"])
    assert (by_rel["rel_id"] == "eventA_rel0").all()

    by_site = db.get_records(site_ids=["siteA"])
    assert (by_site["site_id"] == "siteA").all()

    by_component = db.get_records(component="000")
    assert (by_component["component"] == "000").all()

    db.add_records(
        pd.DataFrame(
            {
                "rel_id": ["eventA_rel0"],
                "site_id": ["siteA"],
                "component": ["090"],
                "kind": ["gmm"],
                "gmm_key": ["TestGMM2020"],
            }
        )
    )
    by_gmm_key = db.get_records(gmm_key="TestGMM2020")
    assert (by_gmm_key["gmm_key"] == "TestGMM2020").all()


def test_get_psa_and_fas_sigma(db):
    psa = db.get_psa(sigma=True)
    assert all(f"{p}_sigma" in psa.columns for p in PERIODS)

    fas = db.get_fas(sigma=True)
    assert all(f"{f}_sigma" in fas.columns for f in FREQUENCIES)


def test_rotd_component_nulls_undefined_scalars(tmp_path):
    db = IMDB.create(tmp_path / "rotd.duckdb", periods=[], components=("rotd50",))
    db.add_events(pd.DataFrame({"event_id": ["e1"]}))
    db.add_realisations(pd.DataFrame({"rel_id": ["r1"], "event_id": ["e1"]}))
    db.add_sites(pd.DataFrame({"site_id": ["s1"], "lat": [-43.5], "lon": [172.6]}))

    db.add_records(
        pd.DataFrame(
            {
                "rel_id": ["r1"],
                "site_id": ["s1"],
                "component": ["rotd50"],
                "kind": ["simulated"],
                "PGA": [0.5],
                "CAV": [1.2],
            }
        )
    )

    scalars = db.get_scalars(ims=["PGA", "CAV"])
    assert scalars["PGA"].iloc[0] == 0.5
    assert pd.isna(scalars["CAV"].iloc[0])
    db.close()


def _set_schema_version(path, value):
    con = ibis.duckdb.connect(path, read_only=False)
    con.raw_sql(f"UPDATE db_meta SET value = '{value}' WHERE key = 'schema_version'")
    con.disconnect()


def test_rotd_orientations_round_trip(tmp_path):
    """Default databases hold the RotD orientations alongside the RotD values."""
    with IMDB.create(
        tmp_path / "orientation.duckdb", periods=PERIODS, frequencies=FREQUENCIES
    ) as db:
        db.add_sites(pd.DataFrame({"site_id": ["s1"], "lat": [-43.5], "lon": [172.6]}))
        db.add_events(pd.DataFrame({"event_id": ["e1"]}))
        db.add_realisations(pd.DataFrame({"rel_id": ["e1"], "event_id": ["e1"]}))
        psa = np.array([np.full(len(PERIODS), 0.5), np.full(len(PERIODS), 135.0)])
        fas = np.array(
            [np.full(len(FREQUENCIES), 0.1), np.full(len(FREQUENCIES), 20.0)]
        )
        db.add_records(
            pd.DataFrame(
                {
                    "rel_id": "e1",
                    "site_id": "s1",
                    "component": ["rotd100", "rotd100_orientation"],
                    "kind": "simulated",
                    "PGA": [0.3, 45.0],
                }
            ),
            pSA=psa,
            FAS=fas,
        )

        component = "rotd100_orientation"
        assert (db.get_psa(component=component).to_numpy() == 135.0).all()
        assert (db.get_fas(component=component).to_numpy() == 20.0).all()
        assert db.get_scalars(component=component)["PGA"].tolist() == [45.0]
        assert (db.get_psa(component="rotd100").to_numpy() == 0.5).all()
        assert db.validate() == []


def test_create_rejects_existing_path_names_the_path(tmp_path):
    path = tmp_path / "existing.duckdb"
    IMDB.create(path, periods=[]).close()

    with pytest.raises(FileExistsError) as excinfo:
        IMDB.create(path, periods=[])
    assert str(excinfo.value) == f"{path} already exists"


def test_create_returns_writable_database(tmp_path):
    with IMDB.create(tmp_path / "new.duckdb", periods=[]) as db:
        assert db.read_only is False
        db.add_events(pd.DataFrame({"event_id": ["eventZ"]}))
        assert list(db.get_events().index) == ["eventZ"]


def test_default_open_is_read_only(db):
    path = db.path
    db.close()

    reader = IMDB(path)
    assert reader.read_only is True
    with reader, pytest.raises(Exception, match="read-only"):
        reader.add_events(pd.DataFrame({"event_id": ["eventZ"]}))

    with IMDB(path, read_only=False) as writer:
        assert list(writer.get_events().index) == EVENTS


def test_explicit_read_only_open_rejects_writes(db):
    path = db.path
    db.close()

    with (
        IMDB(path, read_only=True) as reader,
        pytest.raises(Exception, match="read-only"),
    ):
        reader.con.raw_sql("DELETE FROM events")

    with IMDB(path, read_only=True) as reader:
        assert list(reader.get_events().index) == EVENTS


def test_default_open_accepts_read_compatible_old_schema_version(db):
    path = db.path
    db.close()
    _set_schema_version(path, "1")

    with IMDB(path) as reopened:
        assert reopened.db_meta["schema_version"] == "1"


@pytest.mark.parametrize(
    ("read_only", "version", "mode"),
    [
        (True, "stale", "read-only"),
        (False, "1", "read-write"),
        (False, "stale", "read-write"),
    ],
)
def test_schema_version_mismatch_message(db, read_only, version, mode):
    path = db.path
    db.close()
    _set_schema_version(path, version)

    reopened = IMDB(path, read_only=read_only)
    with pytest.raises(RuntimeError) as excinfo:
        reopened.open()
    assert str(excinfo.value) == (
        f"database schema version {version!r} is not usable {mode} "
        f"by this imdb version (schema {schema.SCHEMA_VERSION!r}); "
        "the database needs rebuilding with a matching imdb version"
    )
    # The failed open leaves the connection closed
    with pytest.raises(RuntimeError, match="not open"):
        _ = reopened.con


def _sorted_table(db, name, order_by):
    return db.con.table(name).to_pandas().sort_values(order_by).reset_index(drop=True)


def test_create_populates_lookup_tables(tmp_path):
    periods = [0.01, 0.3, 3.0]
    frequencies = [0.5, 2.0]
    with IMDB.create(
        tmp_path / "lookup.duckdb", periods=periods, frequencies=frequencies
    ) as db:
        period_table = _sorted_table(db, "periods", "period_index")
        assert list(period_table.columns) == ["period_index", "period"]
        assert period_table["period_index"].tolist() == [1, 2, 3]
        assert period_table["period"].tolist() == periods

        freq_table = _sorted_table(db, "frequencies", "freq_index")
        assert list(freq_table.columns) == ["freq_index", "frequency"]
        assert freq_table["freq_index"].tolist() == [1, 2]
        assert freq_table["frequency"].tolist() == frequencies

        units = db.con.table("im_units").to_pandas()
        assert list(units.columns) == ["im", "unit"]
        assert dict(zip(units["im"], units["unit"], strict=True)) == schema.IM_UNITS

        notes = db.con.table("notes").to_pandas()
        assert list(notes.columns) == ["topic", "note"]
        assert dict(zip(notes["topic"], notes["note"], strict=True)) == schema.NOTES


def test_create_without_frequencies_has_empty_frequency_grid(tmp_path):
    with IMDB.create(tmp_path / "nofreq.duckdb", periods=[1.0]) as db:
        assert db.con.table("frequencies").count().execute() == 0
        assert db.db_meta["n_frequencies"] == "0"
        assert db.db_meta["n_periods"] == "1"


def test_create_db_meta_defaults(tmp_path):
    before = datetime.datetime.now(datetime.UTC)
    with IMDB.create(
        tmp_path / "meta.duckdb",
        periods=PERIODS,
        frequencies=FREQUENCIES,
        components=COMPONENTS,
        db_meta={"source": "unit test"},
    ) as db:
        meta = db.db_meta
    after = datetime.datetime.now(datetime.UTC)

    assert set(meta) == {
        "source",
        "schema_version",
        "components",
        "n_periods",
        "n_frequencies",
        "created_at",
        "imdb_version",
    }
    assert meta["source"] == "unit test"
    assert meta["components"] == ",".join(COMPONENTS)
    assert meta["n_periods"] == str(len(PERIODS))
    assert meta["n_frequencies"] == str(len(FREQUENCIES))
    assert meta["imdb_version"] == metadata.version("ucgmsim-imdb")

    created_at = datetime.datetime.fromisoformat(meta["created_at"])
    # created_at is a timezone-aware UTC timestamp
    assert created_at.utcoffset() == datetime.timedelta(0)
    assert before <= created_at <= after


def test_validate_detects_site_event_unknown_foreign_keys(db):
    db.con.raw_sql(
        "INSERT INTO site_event (site_int_id, event_int_id, rrup) "
        "VALUES (999999, 999999, 1.0)"
    )
    problems = db.validate()
    assert "site_event: 1 rows with an unknown site_int_id" in problems
    assert "site_event: 1 rows with an unknown event_int_id" in problems


def test_validate_detects_duplicate_site_event_key(db):
    db.con.raw_sql(
        "INSERT INTO site_event (site_int_id, event_int_id, rrup) "
        "SELECT site_int_id, event_int_id, 5.0 FROM site_event LIMIT 1"
    )
    problems = db.validate()
    assert "site_event: 1 duplicate (site_int_id, event_int_id) keys" in problems


def test_validate_detects_record_event_realisation_mismatch(db):
    db.con.raw_sql(
        "UPDATE records SET event_int_id = ("
        "SELECT max(event_int_id) FROM events) "
        "WHERE record_int_id = ("
        "SELECT min(record_int_id) FROM records r JOIN realisations rl "
        "USING (rel_int_id) WHERE rl.event_int_id <> "
        "(SELECT max(event_int_id) FROM events))"
    )
    problems = db.validate()
    assert (
        "records: 1 rows whose event_int_id disagrees with their realisation"
        in problems
    )


def test_add_records_accepts_all_nan_gmm_key(db):
    db.add_sites(pd.DataFrame({"site_id": ["siteD"], "lat": [-43.8], "lon": [172.9]}))
    df = pd.DataFrame(
        {
            "rel_id": ["eventA_rel0"],
            "site_id": ["siteD"],
            "component": ["000"],
            "kind": ["simulated"],
            "gmm_key": [np.nan],
            "PGA": [1.0],
        }
    )
    db.add_records(df)

    records = db.get_records(site_ids=["siteD"])
    assert len(records) == 1
    assert records["gmm_key"].isna().all()

    with pytest.raises(ValueError, match="already exist"):
        db.add_records(df)


def _n_memtables(db):
    return db.con.con.execute(
        "SELECT count(*) FROM duckdb_views() "
        "WHERE temporary AND view_name LIKE 'ibis_pandas_memtable_%'"
    ).fetchone()[0]


def test_writes_and_reads_release_their_memtables(db):
    # ibis registers every inserted DataFrame and every ibis.memtable as a
    # temporary DuckDB view it only drops at interpreter exit (issue #25).
    before = _n_memtables(db)
    db.add_events(pd.DataFrame({"event_id": ["eventC"]}))
    db.add_realisations(
        pd.DataFrame({"rel_id": ["eventC_rel0"], "event_id": ["eventC"]})
    )
    db.add_sites(pd.DataFrame({"site_id": ["siteD"], "lat": [-43.8], "lon": [172.0]}))
    db.add_site_event(pd.DataFrame({"site_id": ["siteD"], "event_id": ["eventC"]}))
    db.add_records(
        pd.DataFrame(
            {
                "rel_id": "eventC_rel0",
                "site_id": ["siteD"],
                "component": "000",
                "kind": "simulated",
                "PGA": 1.0,
            }
        ),
        pSA=np.ones((1, len(PERIODS))),
        FAS=np.ones((1, len(FREQUENCIES))),
    )
    ids = db.get_records().index[:3].tolist()
    db.get_records(record_int_ids=ids)
    db.get_psa(record_int_ids=ids)
    db.get_fas(record_int_ids=ids)
    db.get_scalars(record_int_ids=ids)
    db._ims_by_record("psa_ims", "pSA", np.array(ids), len(PERIODS))
    assert _n_memtables(db) == before


def test_releasing_memtables_keeps_callers_own(db):
    mine = ibis.memtable({"x": [1, 2]})
    db.con.execute(mine)
    n = _n_memtables(db)
    db.add_events(pd.DataFrame({"event_id": ["eventC"]}))
    assert _n_memtables(db) == n
    assert db.con.execute(mine)["x"].tolist() == [1, 2]


def test_int_ids_start_at_zero_and_stay_contiguous_across_batches(tmp_path):
    """Each add_* assigns contiguous int ids continuing from the current max, from 0."""
    db = IMDB.create(tmp_path / "ids.duckdb", periods=[1.0])
    try:
        db.add_events(pd.DataFrame({"event_id": ["e0", "e1"]}))
        db.add_events(pd.DataFrame({"event_id": ["e2", "e3", "e4"]}))
        events = db.get_events()
        assert events.loc[["e0", "e1", "e2", "e3", "e4"], "event_int_id"].tolist() == [
            0,
            1,
            2,
            3,
            4,
        ]

        db.add_realisations(pd.DataFrame({"rel_id": ["r0"], "event_id": ["e0"]}))
        db.add_realisations(
            pd.DataFrame({"rel_id": ["r1", "r2"], "event_id": ["e1", "e4"]})
        )
        rels = db.get_realisations()
        assert rels.loc[["r0", "r1", "r2"], "rel_int_id"].tolist() == [0, 1, 2]
        assert rels.loc[["r0", "r1", "r2"], "event_int_id"].tolist() == [0, 1, 4]

        db.add_sites(pd.DataFrame({"site_id": ["s0"], "lat": [-43.0], "lon": [172.0]}))
        db.add_sites(pd.DataFrame({"site_id": ["s1"], "lat": [-44.0], "lon": [171.0]}))
        sites = db.get_sites()
        assert sites.loc[["s0", "s1"], "site_int_id"].tolist() == [0, 1]
    finally:
        db.close()


def test_add_events_and_realisations_replace_caller_supplied_int_ids(db, tmp_path):
    """Rows copied from another IMDB keep their string ids but get fresh int ids.

    `get_events`/`get_realisations` return the source database's integer ids;
    feeding those rows into a different database must not reuse them, and the
    realisation's `event_int_id` must point at the target's copy of the event.
    """
    target = IMDB.create(tmp_path / "copy.duckdb", periods=PERIODS)
    try:
        target.add_events(pd.DataFrame({"event_id": ["other"]}))

        # eventB alone: it must get id 1 here, after "other", whatever its id was.
        events = db.get_events().reset_index()
        events = events[events["event_id"] == "eventB"]
        events["event_int_id"] = 42  # a stale id that must be ignored
        target.add_events(events)

        got_events = target.get_events()
        assert got_events.loc[["other", "eventB"], "event_int_id"].tolist() == [0, 1]
        assert got_events.loc["eventB", "magnitude"] == 7.0

        rels = db.get_realisations().reset_index()
        rels = rels[rels["rel_id"].str.startswith("eventB")].copy()
        rels["event_id"] = "eventB"
        rels["event_int_id"] = 42
        rels["rel_int_id"] = 42
        target.add_realisations(rels)

        got_rels = target.get_realisations().sort_values("rel_int_id")
        assert got_rels.index.tolist() == ["eventB_rel0", "eventB_rel1"]
        assert got_rels["rel_int_id"].tolist() == [0, 1]
        assert got_rels["event_int_id"].tolist() == [1, 1]
        assert target.validate() == []
    finally:
        target.close()
