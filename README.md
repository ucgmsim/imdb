# IMDB

A library for reading and writing intensity measure databases (IMDBs), DuckDB
databases of intensity measures (IMs) from physics-based ground-motion simulation,
empirical ground-motion model (GMM) prediction, and observed ground motion.

One database per run set. Every database uses the same schema unchanged and is
self-contained. A database may mix `kind`s of record freely, distinguished per row. Schema is documented in full in `imdb/schema.py` (the single source of truth for the DDL); this README summarises it.

## Schema

Thirteen tables: four dimensions (`events`, `realisations`, `sites`, `site_event`),
one identity table (`records`), three IM tables (`psa_ims`, `fas_ims`,
`scalars_ims`), two IM vocabulary tables (`periods`, `frequencies`), and three
documentation tables (`db_meta`, `im_units`, `notes`).

A ground motion is identified by `(rel_id, site_id, component, kind, gmm_key)`.
Response spectra and Fourier spectra are stored as one array per record; scalar IMs
as named columns. Every IM column has a paired `<IM>_sigma` column/array (ln-space
total standard deviation), populated for `kind = "gmm"` records and NULL for
every other kind.

```mermaid
erDiagram
    events       ||--o{ realisations : "FK, declared"
    events       ||--o{ site_event   : "logical"
    sites        ||--o{ site_event   : "logical"
    realisations ||--o{ records      : "logical"
    sites        ||--o{ records      : "logical"
    records      ||--o| psa_ims      : "record_int_id"
    records      ||--o| fas_ims      : "record_int_id"
    records      ||--o| scalars_ims  : "record_int_id"
    periods      ||--o{ psa_ims      : "period_index indexes pSA[]"
    frequencies  ||--o{ fas_ims      : "freq_index indexes FAS[]"

    events {
        INTEGER     event_int_id PK
        VARCHAR     event_id UK "stable identity"
        FLOAT       magnitude
        tect_type_t tect_type "ENUM, 4 values"
        FLOAT       dip
        FLOAT       dip_dir
        FLOAT       dtop
        FLOAT       dbottom
        FLOAT       length
        VARCHAR     source_wkt
        VARCHAR     trace_wkt
        VARCHAR     domain_wkt
        VARCHAR     metadata "JSON"
    }

    realisations {
        INTEGER rel_int_id PK
        VARCHAR rel_id UK "stable identity"
        INTEGER event_int_id FK
        FLOAT   magnitude
        FLOAT   rake
        FLOAT   hypo_lat
        FLOAT   hypo_lon
        FLOAT   hypo_depth
        VARCHAR metadata "JSON"
    }

    sites {
        INTEGER site_int_id PK
        VARCHAR site_id UK "stable identity"
        FLOAT   lat
        FLOAT   lon
        FLOAT   vs30 "m/s"
        FLOAT   z1p0 "km"
        FLOAT   z2p5 "km"
        VARCHAR metadata "JSON"
    }

    site_event {
        INTEGER site_int_id "logical key"
        INTEGER event_int_id "logical key"
        FLOAT   rrup "km, event level"
        FLOAT   rjb "km, event level"
        FLOAT   rx "km, event level"
        FLOAT   ry "km, event level"
        VARCHAR metadata "JSON"
    }

    records {
        BIGINT         record_int_id "nextval, file-local, no PK"
        INTEGER        event_int_id "denormalised, derived from rel_int_id"
        INTEGER        rel_int_id "logical key"
        INTEGER        site_int_id "logical key"
        VARCHAR        component "logical key"
        record_kind_t  kind "ENUM: simulated, simulated_lf, simulated_hf, gmm, observed. logical key"
        VARCHAR        gmm_key "logical key. NULL unless kind=gmm"
    }

    psa_ims {
        BIGINT      record_int_id "no row means no pSA"
        FLOAT_ARRAY pSA "one array per record"
        FLOAT_ARRAY pSA_sigma "ln-space total sigma, same grid as pSA"
    }

    fas_ims {
        BIGINT      record_int_id "no row means no FAS"
        FLOAT_ARRAY FAS "one array per record"
        FLOAT_ARRAY FAS_sigma "ln-space total sigma, same grid as FAS"
    }

    scalars_ims {
        BIGINT record_int_id "no row means no scalars"
        FLOAT  PGA "g"
        FLOAT  PGV "cm/s"
        FLOAT  PGD "cm"
        FLOAT  CAV "m/s, NULL on rotd"
        FLOAT  AI "m/s, NULL on rotd"
        FLOAT  Ds575 "s, NULL on rotd"
        FLOAT  Ds595 "s, NULL on rotd"
        FLOAT  MMI "intensity (1), from PGV"
    }
```

*(`db_meta`, `notes`, `im_units`, `periods` and `frequencies` are omitted from the
diagram above for space; see `imdb/schema.py` for the full DDL, including the
`_sigma` column on every scalar IM.)*

### Key conventions

- **Identity**: `event_id`, `rel_id` and `site_id` are stable. The integer
  surrogates (`event_int_id`, `rel_int_id`, `site_int_id`, `record_int_id`) are
  assigned at ingest and change on rebuild; nothing outside the database may
  reference them.
- **Array indexing is 1-based**: `periods.period_index` and `frequencies.freq_index`
  match DuckDB list indexing, so `pSA[period_index]` and `FAS[freq_index]` need no
  offset.
- **IM coverage is row presence**: a record has at most one row in each of
  `psa_ims`, `fas_ims` and `scalars_ims`. A missing row means that IM type is not
  held for that record, not NULL.
- **Components**: `000`, `090`, `ver`, `geom`, `rotd0`, `rotd50`, `rotd100`,
  `rotd0_orientation`, `rotd100_orientation` and `eas` (FAS only). A database may
  hold any subset, listed in `db_meta.components`; the writer validates against it.
  `scalars_ims.CAV`, `AI`, `Ds575` and `Ds595` are NULL for `rotd*` components;
  `PGA`, `PGV`, `PGD` and `MMI` are populated for every component, except that
  `MMI` is NULL for the orientations.
- **RotD orientations**: `rotd0_orientation` and `rotd100_orientation` records hold
  the angle in degrees at which RotD0 or RotD100 occurs, not an IM value, so
  `im_units` does not apply to them. Filter on `component` before aggregating.
- **Record kind**: `simulated` (physics-based simulation; for a hybrid
  simulation, the broadband motion), `simulated_lf` and `simulated_hf` (schema
  version 4+: the low-frequency deterministic and high-frequency stochastic parts
  of a hybrid simulation, before they are combined into the broadband), `gmm`
  (empirical GMM prediction) or `observed` (recorded ground motion). Filtering on
  `kind = "simulated"` gives one simulated motion per site and component, as before
  version 4. `gmm_key` identifies the
  model, e.g. `"Bradley_2013"`, and is NULL unless `kind = "gmm"`.
- **Units**: linear, physical units; log is a read-time transform (`g` for pSA/PGA,
  `cm/s` for PGV, `cm` for PGD, `m/s` for CAV/AI, `s` for Ds575/Ds595, see
  `im_units`). Every `_sigma` column/array except `MMI_sigma` is the exception:
  ln-space total standard deviation, dimensionless. `MMI_sigma` is in intensity
  units, since MMI is not lognormal.
- **MMI** (schema version 3+): Modified Mercalli intensity, dimensionless (unit
  `1`); don't log-transform it. Following IM_calculation v2026.11.2, it is
  computed from each component's PGV with Worden et al. (2012) and clipped to
  [1, 10]. Databases at schema version 1 or 2 open read-only and have no `MMI`
  column; `get_scalars` leaves it out for them.
- **Constraints**: `PRIMARY KEY`/`UNIQUE`/`FOREIGN KEY` appear only on the four
  dimension tables. The large tables (`site_event`, `records`, `psa_ims`,
  `fas_ims`, `scalars_ims`) have none; their logical keys are documented in
  `notes` and enforced by the writer, not the schema.

## Usage

```python
from imdb import IMDB

# read
with IMDB("run_set.duckdb") as db:
    records = db.get_records(event_ids=["event1"], component="rotd50")
    psa = db.get_psa(periods=[0.1, 1.0], event_ids=["event1"])
    scalars = db.get_scalars(ims=["PGA", "PGV"])

# write
db = IMDB.create("new.duckdb", periods=[0.1, 0.2, 1.0])
db.add_events(events_df)
db.add_realisations(realisations_df)
db.add_sites(sites_df)
db.add_site_event(site_event_df)
db.add_records(
    records_df
)  # rel_id, site_id, component, kind, pSA, FAS, scalar IM columns
db.validate()
db.close()
```

## Development

```
uv sync --all-groups
uv run pytest -q
uv run ruff check
uv run ruff format
uv run ty check
```
