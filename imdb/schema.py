"""DDL and fixed vocabulary for the IMDB schema (version: see `SCHEMA_VERSION`).

Facts only, no logic. `DDL` is the single source of truth for the schema; nothing
else in this library composes column lists by hand.
"""

SCHEMA_VERSION = "4"

# Older `schema_version`s a database can still be opened *read-only* under,
# besides `SCHEMA_VERSION` itself.
# Writing (`read_only=False`) still requires an exact `SCHEMA_VERSION` match.
READ_COMPATIBLE_SCHEMA_VERSIONS = frozenset({SCHEMA_VERSION, "3", "2", "1"})

DDL = """
CREATE TABLE db_meta  (key VARCHAR PRIMARY KEY, value VARCHAR NOT NULL);
CREATE TABLE notes    (topic VARCHAR PRIMARY KEY, note VARCHAR NOT NULL);
CREATE TABLE im_units (im VARCHAR PRIMARY KEY, unit VARCHAR NOT NULL);

CREATE TABLE periods (
    period_index INTEGER PRIMARY KEY,
    period       DOUBLE  NOT NULL UNIQUE
);

CREATE TABLE frequencies (
    freq_index   INTEGER PRIMARY KEY,
    frequency    DOUBLE  NOT NULL UNIQUE
);

CREATE TYPE tect_type_t AS ENUM (
    'ACTIVE_SHALLOW', 'VOLCANIC', 'SUBDUCTION_INTERFACE', 'SUBDUCTION_SLAB'
);

CREATE TYPE record_kind_t AS ENUM (
    'simulated', 'simulated_lf', 'simulated_hf', 'gmm', 'observed'
);

CREATE TABLE events (
    event_int_id INTEGER PRIMARY KEY,
    event_id     VARCHAR NOT NULL UNIQUE,
    magnitude    FLOAT,
    tect_type    tect_type_t,
    dip          FLOAT,
    dip_dir      FLOAT,
    dtop         FLOAT,
    dbottom      FLOAT,
    length       FLOAT,
    source_wkt   VARCHAR,
    trace_wkt    VARCHAR,
    domain_wkt   VARCHAR,
    metadata     VARCHAR
);

CREATE TABLE realisations (
    rel_int_id   INTEGER PRIMARY KEY,
    rel_id       VARCHAR NOT NULL UNIQUE,
    event_int_id INTEGER NOT NULL REFERENCES events(event_int_id),
    magnitude    FLOAT,
    rake         FLOAT,
    hypo_lat     FLOAT,
    hypo_lon     FLOAT,
    hypo_depth   FLOAT,
    metadata     VARCHAR
);

CREATE TABLE sites (
    site_int_id INTEGER PRIMARY KEY,
    site_id     VARCHAR NOT NULL UNIQUE,
    lat         FLOAT NOT NULL,
    lon         FLOAT NOT NULL,
    vs30        FLOAT,
    z1p0        FLOAT,
    z2p5        FLOAT,
    is_real     BOOLEAN NOT NULL DEFAULT TRUE,
    metadata    VARCHAR
);

CREATE TABLE site_event (
    site_int_id  INTEGER NOT NULL,
    event_int_id INTEGER NOT NULL,
    rrup         FLOAT,
    rjb          FLOAT,
    rx           FLOAT,
    ry           FLOAT,
    metadata     VARCHAR
);

CREATE SEQUENCE record_int_id_seq START 1;

CREATE TABLE records (
    record_int_id BIGINT DEFAULT nextval('record_int_id_seq'),
    event_int_id  INTEGER NOT NULL,
    rel_int_id    INTEGER NOT NULL,
    site_int_id   INTEGER NOT NULL,
    component     VARCHAR NOT NULL,
    kind          record_kind_t NOT NULL DEFAULT 'simulated',
    gmm_key       VARCHAR
);

CREATE TABLE psa_ims (record_int_id BIGINT NOT NULL, pSA FLOAT[], pSA_sigma FLOAT[]);
CREATE TABLE fas_ims (record_int_id BIGINT NOT NULL, FAS FLOAT[], FAS_sigma FLOAT[]);

CREATE TABLE scalars_ims (
    record_int_id BIGINT NOT NULL,
    PGA           FLOAT,
    PGA_sigma     FLOAT,
    PGV           FLOAT,
    PGV_sigma     FLOAT,
    PGD           FLOAT,
    PGD_sigma     FLOAT,
    CAV           FLOAT,
    CAV_sigma     FLOAT,
    AI            FLOAT,
    AI_sigma      FLOAT,
    Ds575         FLOAT,
    Ds575_sigma   FLOAT,
    Ds595         FLOAT,
    Ds595_sigma   FLOAT,
    MMI           FLOAT,
    MMI_sigma     FLOAT
);
"""

COMPONENTS = (
    "000",
    "090",
    "ver",
    "geom",
    "rotd0",
    "rotd50",
    "rotd100",
    "rotd0_orientation",
    "rotd100_orientation",
    "eas",
)

RECORD_KINDS = ("simulated", "simulated_lf", "simulated_hf", "gmm", "observed")
"""The values of `records.kind`, as in `record_kind_t`."""

SIMULATED_KINDS = ("simulated", "simulated_lf", "simulated_hf")
"""The kinds of simulated record: broadband, and its low- and high-frequency parts."""

SCALAR_IMS = ("PGA", "PGV", "PGD", "CAV", "AI", "Ds575", "Ds595", "MMI")

ROTD_UNDEFINED = frozenset({"CAV", "AI", "Ds575", "Ds595"})

TECT_TYPES = ("ACTIVE_SHALLOW", "VOLCANIC", "SUBDUCTION_INTERFACE", "SUBDUCTION_SLAB")

IM_UNITS = {
    "pSA": "g",
    "FAS": "g.s",
    "PGA": "g",
    "PGV": "cm/s",
    "PGD": "cm",
    "CAV": "m/s",
    "AI": "m/s",
    "Ds575": "s",
    "Ds595": "s",
    "MMI": "1",
}

NOTES = {
    "logical keys": (
        "site_event's logical key is (site_int_id, event_int_id); records' logical key is "
        "(rel_int_id, site_int_id, component, kind, gmm_key). Neither is enforced by a "
        "constraint; the writer is responsible for not creating duplicates."
    ),
    "record kind": (
        "records.kind is 'simulated' (physics-based simulation, the broadband motion "
        "for a hybrid simulation), 'simulated_lf' or 'simulated_hf' (the low-frequency "
        "deterministic or high-frequency stochastic part of a hybrid simulation, before "
        "they are combined into the broadband), 'gmm' (empirical ground-motion model "
        "prediction) or 'observed' (real recorded ground motion). "
        "gmm_key identifies the model, e.g. 'Bradley_2013'; NULL unless kind = 'gmm', and "
        "not validated against a fixed vocabulary. A gmm/observed record still needs a "
        "rel_int_id: for a fault with no per-realisation concept, that is the event's "
        "synthetic realisation."
    ),
    "array indexing is 1-based": (
        "periods.period_index and frequencies.freq_index are 1-based, matching DuckDB list "
        "indexing, so pSA[period_index] and FAS[freq_index] need no offset. len(pSA) equals "
        "the row count of periods; len(FAS) equals the row count of frequencies."
    ),
    "identity and rebuild stability": (
        "event_id, rel_id and site_id are stable. The integer surrogates event_int_id, "
        "rel_int_id, site_int_id and record_int_id are assigned at ingest and change on rebuild; "
        "nothing outside the database may reference them. External references use "
        "(rel_id, site_id, component, kind, gmm_key)."
    ),
    "component vocabulary": (
        "000, 090, ver, geom, rotd0, rotd50, rotd100, following IM_calculation, plus eas "
        "(effective amplitude spectrum, FAS only) and the angles rotd0_orientation and "
        "rotd100_orientation. A database may hold any subset; db_meta.components lists "
        "which. The writer validates against that list."
    ),
    "rotd orientations are angles": (
        "Records with component rotd0_orientation or rotd100_orientation hold the angle, in "
        "degrees, at which rotd0 or rotd100 occurs, not an IM value, so im_units does not "
        "apply to them. pSA and FAS have one angle per period or frequency. MMI is NULL. "
        "Filter on component before aggregating any IM column."
    ),
    "rotd scalars are undefined": (
        "scalars_ims.CAV, AI, Ds575 and Ds595 are NULL for rotd* components. PGA, PGV, "
        "PGD and MMI are populated for every component, except that MMI is NULL for the "
        "rotd orientations."
    ),
    "units": (
        "Linear, physical units; log is a read-time transform. Every IM unit is a row in "
        "im_units, except that the rotd orientation components are in degrees. Outside the IM tables: distances km, vs30 m/s, z1p0 and z2p5 km, depths "
        "km, angles degrees, coordinates WGS84. Every *_sigma column/array except "
        "MMI_sigma is the exception: a ln-space (natural-log) total standard deviation, "
        "dimensionless, not the linear physical unit of its paired IM column. MMI_sigma is "
        "a standard deviation in intensity units (see the MMI note). Populated for "
        "kind = 'gmm', NULL for every other kind."
    ),
    "MMI": (
        "scalars_ims.MMI is Modified Mercalli intensity, a dimensionless intensity scale "
        "(unit '1'), not a physical amplitude, so don't log-transform it. Following "
        "IM_calculation (v2026.11.2+), simulated MMI is computed from the same "
        "component's PGV with Worden et al. (2012), clipped to [1, 10], so it is defined "
        "for every component except the rotd orientations. It is NULL where the source data has none "
        "(e.g. IMs computed before IM_calculation added MMI). MMI_sigma is in intensity "
        "units, not ln-space, because MMI is modelled as normal, not lognormal. Databases "
        "built before schema version 3 have no MMI or MMI_sigma columns."
    ),
    "metadata columns are JSON": (
        "events, realisations, sites and site_event each carry a metadata VARCHAR holding a "
        "JSON object. Read with json_extract_string(metadata, '$.key'). Keys are free-form, "
        "per-dataset; not declared or validated by the writer."
    ),
    "is_real": (
        "sites.is_real distinguishes real sites (station/grid locations, the default) from "
        "virtual simulation sites."
    ),
    "distances are event level": (
        "rrup, rjb, rx and ry are measured to the rupture surface and are defined at the "
        "event level, shared across all realisations of an event. Hypocentral and "
        "epicentral distance are not stored; compute them from realisations.hypo_* and "
        "sites.lat/lon."
    ),
    "synthetic realisations": (
        "Every event has at least one realisation. A dataset with no realisation concept "
        "gets exactly one per event, with rel_id equal to event_id."
    ),
    "record_int_id is file-local": (
        "record_int_id is a surrogate scoped to this database file only; it is not stable "
        "across rebuilds or between databases."
    ),
    "physical sort order": (
        "Rows are written in event order, so event_int_id and record_int_id are monotonic and "
        "event filters prune row groups. Site filters do not prune. db_meta.sort_order "
        "records the ordering used."
    ),
    "provenance": (
        "db_meta.source, creator, created_at and imdb_version record where the data in this "
        "database came from and what built it."
    ),
}
