"""Read and write intensity measure databases (IMDBs)."""

import contextlib
import datetime
import logging
from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path
from typing import Any, Self

import ibis
import numpy as np
import pandas as pd
from ibis import _
from ibis.backends.duckdb import Backend as DuckDBBackend

from imdb import schema

logger = logging.getLogger(__name__)

#: Relative tolerance for two frequencies to count as the same grid point
FREQUENCY_RTOL = 1e-6


def _match_grid(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Find each value's position on a grid, within `FREQUENCY_RTOL`.

    Parameters
    ----------
    values : np.ndarray
        Values to look up.
    grid : np.ndarray
        Grid to look them up on, in any order.

    Returns
    -------
    np.ndarray
        0-based grid position of each value, -1 where it isn't on the grid.
    """
    values = np.asarray(values, dtype=float)
    positions = np.full(len(values), -1, dtype=int)
    if not len(grid) or not len(values):
        return positions
    order = np.argsort(grid)
    sorted_grid = np.asarray(grid, dtype=float)[order]
    right = np.clip(np.searchsorted(sorted_grid, values), 0, len(grid) - 1)
    left = np.clip(right - 1, 0, len(grid) - 1)
    for candidate in (left, right):
        close = np.isclose(sorted_grid[candidate], values, rtol=FREQUENCY_RTOL, atol=0)
        positions = np.where((positions < 0) & close, order[candidate], positions)
    return positions


_MEMTABLE_VIEWS_SQL = (
    "SELECT view_name FROM duckdb_views() "
    "WHERE temporary AND view_name LIKE 'ibis_pandas_memtable_%'"
)


class IMDB:
    """A DuckDB-backed intensity measure database.

    Parameters
    ----------
    path : Path
        Path to the database file.
    read_only : bool
        Open the database read-only.
    """

    def __init__(self, path: Path, read_only: bool = True) -> None:
        """Set up the database path; does not open a connection.

        Parameters
        ----------
        path : Path
            Path to the database file.
        read_only : bool
            Open the database read-only.
        """
        self.path = Path(path)
        self.read_only = read_only
        self._con: DuckDBBackend | None = None

    @property
    def con(self) -> DuckDBBackend:
        """The underlying ibis connection. Raises if the database is not open.

        Returns
        -------
        DuckDBBackend
            The open ibis connection.
        """
        if self._con is None:
            raise RuntimeError(
                "database is not open; call .open() or use as a context manager"
            )
        return self._con

    def open(self) -> Self:
        """Open the database connection, if not already open.

        Read-only allows any version in `schema.READ_COMPATIBLE_SCHEMA_VERSIONS`;
        read-write requires an exact match with `schema.SCHEMA_VERSION`.

        Returns
        -------
        Self
            This database, open for use.

        Raises
        ------
        RuntimeError
            If the database's `schema_version` isn't acceptable for how
            it's being opened.
        """
        if self._con is None:
            self._con = ibis.duckdb.connect(self.path, read_only=self.read_only)
            if "db_meta" in self._con.list_tables():
                found = self.db_meta.get("schema_version")
                acceptable = (
                    found in schema.READ_COMPATIBLE_SCHEMA_VERSIONS
                    if self.read_only
                    else found == schema.SCHEMA_VERSION
                )
                if not acceptable:
                    self.close()
                    mode = "read-only" if self.read_only else "read-write"
                    raise RuntimeError(
                        f"database schema version {found!r} is not usable {mode} "
                        f"by this imdb version (schema {schema.SCHEMA_VERSION!r}); "
                        "the database needs rebuilding with a matching imdb version"
                    )
        return self

    @property
    def db_meta(self) -> dict[str, str]:
        """The `db_meta` table, as a dict.

        Returns
        -------
        dict of str to str
            The `db_meta` table's `key`/`value` rows.
        """
        df = self.con.table("db_meta").to_pandas()
        return dict(zip(df["key"], df["value"], strict=True))

    def close(self) -> None:
        """Close the database connection."""
        if self._con is not None:
            self._con.disconnect()
            self._con = None

    def __enter__(self) -> Self:
        """Open the database connection."""
        return self.open()

    def __exit__(self, *exc: object) -> None:
        """Close the database connection."""
        self.close()

    @classmethod
    def create(
        cls,
        path: Path,
        periods: list[float],
        frequencies: list[float] | None = None,
        components: tuple[str, ...] = schema.COMPONENTS,
        db_meta: dict[str, str] | None = None,
    ) -> "IMDB":
        """Create a new, empty IMDB and return it open for writing.

        Parameters
        ----------
        path : Path
            Path to the database file to create. Must not already exist.
        periods : list of float
            Response spectral periods, in seconds, that `pSA` arrays are indexed by.
        frequencies : list of float, optional
            Frequencies, in Hz, that `FAS` arrays are indexed by.
        components : tuple of str
            Components this database will hold.
        db_meta : dict of str to str, optional
            Extra `db_meta` entries, merged over the defaults.

        Returns
        -------
        IMDB
            The newly created database, open for writing.
        """
        if Path(path).exists():
            raise FileExistsError(f"{path} already exists")

        frequencies = frequencies or []
        db = cls(path, read_only=False).open()
        try:
            con = db.con
            for statement in schema.DDL.strip().split(";"):
                if statement.strip():
                    con.raw_sql(statement)

            db._insert(
                "periods",
                pd.DataFrame(
                    {"period_index": range(1, len(periods) + 1), "period": periods}
                ),
            )
            db._insert(
                "frequencies",
                pd.DataFrame(
                    {
                        "freq_index": range(1, len(frequencies) + 1),
                        "frequency": frequencies,
                    }
                ),
            )
            db._insert(
                "im_units",
                pd.DataFrame(
                    {"im": schema.IM_UNITS.keys(), "unit": schema.IM_UNITS.values()}
                ),
            )
            db._insert(
                "notes",
                pd.DataFrame(
                    {"topic": schema.NOTES.keys(), "note": schema.NOTES.values()}
                ),
            )

            meta = {
                **(db_meta or {}),
                "schema_version": schema.SCHEMA_VERSION,
                "components": ",".join(components),
                "n_periods": str(len(periods)),
                "n_frequencies": str(len(frequencies)),
                "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
                "imdb_version": version("ucgmsim-imdb"),
            }
            db._insert(
                "db_meta", pd.DataFrame({"key": meta.keys(), "value": meta.values()})
            )
        except BaseException:
            # The existence check above means this call created the file.
            db.close()
            Path(path).unlink(missing_ok=True)
            Path(f"{path}.wal").unlink(missing_ok=True)
            raise
        return db

    def _next_ids(self, table: str, int_col: str, n: int) -> np.ndarray:
        """Return `n` new contiguous integer ids for `table`, starting after the current max.

        Parameters
        ----------
        table : str
            Table to find the current max id in.
        int_col : str
            The integer id column of `table`.
        n : int
            How many new ids to return.

        Returns
        -------
        np.ndarray
            `n` new contiguous integer ids.
        """
        current = self.con.table(table)[int_col].max().to_pandas()
        start = 0 if pd.isna(current) else int(current) + 1  # ty: ignore[invalid-argument-type]
        return np.arange(start, start + n)

    def _id_map(self, table: str, id_col: str, int_col: str) -> pd.Series:
        """Return a `pd.Series` mapping string id to int id for `table`.

        Parameters
        ----------
        table : str
            Table to read the id mapping from.
        id_col : str
            The stable string id column of `table`.
        int_col : str
            The integer surrogate id column of `table`.

        Returns
        -------
        pd.Series
            Indexed by `id_col`, valued by `int_col`.
        """
        df = self.con.table(table).select(id_col, int_col).to_pandas()
        return df.set_index(id_col)[int_col]

    def _columns(self, table: str) -> list[str]:
        """The columns `table` has in this database (older schema versions lack some)."""
        return list(self.con.table(table).columns)

    def _insert(self, table: str, df: pd.DataFrame) -> None:
        """Append `df` to `table`, matching columns by name.

        Registers `df` with DuckDB only for the insert. `ibis`'s `insert` leaves
        its registration (and so `df`) alive until interpreter exit. DuckDB
        replacement scans are not an option, as `ibis` disables them.
        """
        raw = self.con.con
        raw.register("_imdb_insert", df)
        try:
            raw.execute(f"INSERT INTO {table} BY NAME SELECT * FROM _imdb_insert")
        finally:
            raw.unregister("_imdb_insert")

    @contextlib.contextmanager
    def _releasing_memtables(self) -> Iterator[None]:
        """Drop the in-memory tables ibis registers while the block runs.

        ibis registers every inserted DataFrame, and every `ibis.memtable`, with
        DuckDB as a temporary view backed by an Arrow table, and releases them
        only at interpreter exit. Unregister those created inside the block, so
        a long-lived connection does not hold every DataFrame it has written or
        filtered by; views that existed on entry (e.g. a caller's) are kept.
        """
        raw = self.con.con
        before = {name for (name,) in raw.execute(_MEMTABLE_VIEWS_SQL).fetchall()}
        try:
            yield
        finally:
            for (name,) in raw.execute(_MEMTABLE_VIEWS_SQL).fetchall():
                if name not in before:
                    raw.unregister(name)

    def add_events(self, df: pd.DataFrame) -> None:
        """Insert new events.

        Parameters
        ----------
        df : pd.DataFrame
            Must have an `event_id` column; other columns match `events`.
        """
        df = df.copy()
        df["event_int_id"] = self._next_ids("events", "event_int_id", len(df))
        self._insert("events", df)

    def add_realisations(self, df: pd.DataFrame) -> None:
        """Insert new realisations.

        Parameters
        ----------
        df : pd.DataFrame
            Must have `rel_id` and `event_id` columns; other columns match
            `realisations`.
        """
        df = df.copy()
        event_int_id = self._id_map("events", "event_id", "event_int_id")
        df["event_int_id"] = event_int_id.loc[df["event_id"]].to_numpy()
        df = df.drop(columns="event_id")
        df["rel_int_id"] = self._next_ids("realisations", "rel_int_id", len(df))
        self._insert("realisations", df)

    def add_sites(self, df: pd.DataFrame) -> None:
        """Insert new sites.

        Parameters
        ----------
        df : pd.DataFrame
            Must have `site_id`, `lat` and `lon` columns; other columns match `sites`.
        """
        df = df.copy()
        df["site_int_id"] = self._next_ids("sites", "site_int_id", len(df))
        self._insert("sites", df)

    def add_site_event(self, df: pd.DataFrame) -> None:
        """Insert new site-event distance rows.

        Parameters
        ----------
        df : pd.DataFrame
            Must have `site_id` and `event_id` columns; other columns match
            `site_event`.

        Raises
        ------
        ValueError
            If `df` contains duplicate `(site_id, event_id)` rows, or any of them
            already exist in this database.
        """
        df = df.copy()
        site_int_id = self._id_map("sites", "site_id", "site_int_id")
        event_int_id = self._id_map("events", "event_id", "event_int_id")
        df["site_int_id"] = site_int_id.loc[df["site_id"]].to_numpy()
        df["event_int_id"] = event_int_id.loc[df["event_id"]].to_numpy()
        df = df.drop(columns=["site_id", "event_id"])

        key_cols = ["site_int_id", "event_int_id"]
        if df[key_cols].duplicated().any():
            raise ValueError(
                "df contains duplicate site-event rows (same site_id and event_id)"
            )
        existing = (
            self.con.table("site_event")
            .filter(_.event_int_id.isin(df["event_int_id"].unique()))
            .select(*key_cols)
            .to_pandas()
        )
        collisions = df[key_cols].merge(existing, on=key_cols, how="inner")
        if not collisions.empty:
            raise ValueError(
                f"{len(collisions)} site-event row(s) already exist in this "
                "database (same site_id and event_id)"
            )

        self._insert("site_event", df)

    def add_records(
        self,
        df: pd.DataFrame,
        pSA: np.ndarray | None = None,  # noqa: N803
        FAS: np.ndarray | None = None,  # noqa: N803
        pSA_sigma: np.ndarray | None = None,  # noqa: N803
        FAS_sigma: np.ndarray | None = None,  # noqa: N803
    ) -> np.ndarray:
        """Insert new records, and whichever IM tables the input covers.

        A record whose `pSA`/`FAS` row is entirely NaN is not written to that IM
        table at all, matching the schema's row-presence-means-coverage convention.

        Parameters
        ----------
        df : pd.DataFrame
            Must have `rel_id`, `site_id`, `component` and `kind` columns, one
            row per record. May also have a `gmm_key` column (default `NULL`,
            only meaningful for `kind="gmm"`), any of the scalar IM columns
            (`schema.SCALAR_IMS`), and their paired `<IM>_sigma` columns.
        pSA : np.ndarray, optional
            Shape `(len(df), n_periods)`. A row of all NaN means that record has
            no pSA.
        FAS : np.ndarray, optional
            Shape `(len(df), n_frequencies)`. A row of all NaN means that record
            has no FAS.
        pSA_sigma : np.ndarray, optional
            Shape `(len(df), n_periods)`, ln-space total sigma paired with `pSA`.
            Only valid together with `pSA`.
        FAS_sigma : np.ndarray, optional
            Shape `(len(df), n_frequencies)`, ln-space total sigma paired with
            `FAS`. Only valid together with `FAS`.

        Returns
        -------
        np.ndarray
            The `record_int_id` assigned to each row of `df`, in input order.

        Raises
        ------
        ValueError
            If `df` contains duplicate `(rel_id, site_id, component, kind, gmm_key)`
            rows, or any of them already exist in this database.
        """
        df = df.copy()

        if "kind" not in df:
            raise ValueError(
                f"df must have a 'kind' column, one of {list(schema.RECORD_KINDS)}"
            )
        if unknown_kinds := set(df["kind"]) - set(schema.RECORD_KINDS):
            raise ValueError(
                f"kinds not in the schema: {sorted(unknown_kinds)}; "
                f"expected one of {list(schema.RECORD_KINDS)}"
            )
        if "gmm_key" not in df:
            df["gmm_key"] = None
        # An all-missing gmm_key column has float dtype; normalise to object
        # with None so it compares against the string column in the database.
        df["gmm_key"] = df["gmm_key"].astype(object).where(df["gmm_key"].notna(), None)

        unknown = set(df["component"]) - set(self.db_meta["components"].split(","))
        if unknown:
            raise ValueError(f"components not in this database: {sorted(unknown)}")

        n_periods = int(self.db_meta["n_periods"])
        n_frequencies = int(self.db_meta["n_frequencies"])
        if pSA is not None and pSA.shape != (len(df), n_periods):
            raise ValueError(f"pSA must have shape ({len(df)}, {n_periods})")
        if FAS is not None and FAS.shape != (len(df), n_frequencies):
            raise ValueError(f"FAS must have shape ({len(df)}, {n_frequencies})")
        if pSA_sigma is not None and not (
            pSA is not None and pSA_sigma.shape == pSA.shape
        ):
            raise ValueError(
                "pSA_sigma must match pSA's shape, and only be given together with pSA"
            )
        if FAS_sigma is not None and not (
            FAS is not None and FAS_sigma.shape == FAS.shape
        ):
            raise ValueError(
                "FAS_sigma must match FAS's shape, and only be given together with FAS"
            )

        rel_int_id_mapping = self._id_map("realisations", "rel_id", "rel_int_id")
        rel_event_int_id_mapping = self._id_map(
            "realisations", "rel_int_id", "event_int_id"
        )
        site_int_id_mapping = self._id_map("sites", "site_id", "site_int_id")

        df["rel_int_id"] = rel_int_id_mapping.loc[df["rel_id"]].to_numpy()
        df["site_int_id"] = site_int_id_mapping.loc[df["site_id"]].to_numpy()
        df["event_int_id"] = rel_event_int_id_mapping.loc[df["rel_int_id"]].to_numpy()

        key_cols = ["rel_int_id", "site_int_id", "component", "kind", "gmm_key"]
        keys = df[key_cols]
        if keys.duplicated().any():
            raise ValueError(
                "df contains duplicate records (same rel_id, site_id, component, "
                "kind and gmm_key)"
            )
        existing = (
            self.con.table("records")
            .filter(_.rel_int_id.isin(df["rel_int_id"].unique()))
            .select(*key_cols)
            .to_pandas()
        )
        collisions = keys.merge(existing, on=key_cols, how="inner")
        if not collisions.empty:
            raise ValueError(
                f"{len(collisions)} record(s) already exist in this database "
                "(same rel_id, site_id, component, kind and gmm_key)"
            )

        record_int_id = (
            self.con.raw_sql(
                f"SELECT nextval('record_int_id_seq') FROM range({len(df)})"
            )
            .df()["nextval('record_int_id_seq')"]
            .to_numpy()
        )
        df["record_int_id"] = record_int_id

        self.con.raw_sql("BEGIN TRANSACTION")
        try:
            self._insert(
                "records",
                df[
                    [
                        "record_int_id",
                        "event_int_id",
                        "rel_int_id",
                        "site_int_id",
                        "component",
                        "kind",
                        "gmm_key",
                    ]
                ],
            )
            if pSA is not None:
                mask = ~np.isnan(pSA).all(axis=1)
                psa_df = pd.DataFrame(
                    {"record_int_id": record_int_id[mask], "pSA": list(pSA[mask])}
                )
                psa_df["pSA_sigma"] = (
                    list(pSA_sigma[mask]) if pSA_sigma is not None else None
                )
                self._insert("psa_ims", psa_df)
            if FAS is not None:
                mask = ~np.isnan(FAS).all(axis=1)
                fas_df = pd.DataFrame(
                    {"record_int_id": record_int_id[mask], "FAS": list(FAS[mask])}
                )
                fas_df["FAS_sigma"] = (
                    list(FAS_sigma[mask]) if FAS_sigma is not None else None
                )
                self._insert("fas_ims", fas_df)
            scalar_cols = [c for c in schema.SCALAR_IMS if c in df]
            sigma_cols = [f"{c}_sigma" for c in scalar_cols if f"{c}_sigma" in df]
            if scalar_cols:
                scalars = df[["record_int_id", *scalar_cols, *sigma_cols]].copy()
                rotd = df["component"].str.startswith("rotd")
                for col in schema.ROTD_UNDEFINED & set(scalar_cols):
                    scalars.loc[rotd, col] = None
                    if f"{col}_sigma" in scalars:
                        scalars.loc[rotd, f"{col}_sigma"] = None
                self._insert("scalars_ims", scalars)
        except Exception:
            self.con.raw_sql("ROLLBACK")
            raise
        self.con.raw_sql("COMMIT")
        logger.info("inserted %d records", len(df))
        return record_int_id

    def delete_event(self, event_id: str) -> None:
        """Delete an event and everything derived from it, for a clean re-ingest.

        Parameters
        ----------
        event_id : str
            The event to delete.
        """
        event_int_id_subquery = "(SELECT event_int_id FROM events WHERE event_id = ?)"
        record_subquery = f"(SELECT record_int_id FROM records WHERE event_int_id = {event_int_id_subquery})"
        statements = [
            f"DELETE FROM psa_ims WHERE record_int_id IN {record_subquery}",
            f"DELETE FROM fas_ims WHERE record_int_id IN {record_subquery}",
            f"DELETE FROM scalars_ims WHERE record_int_id IN {record_subquery}",
            f"DELETE FROM records WHERE event_int_id = {event_int_id_subquery}",
            f"DELETE FROM site_event WHERE event_int_id = {event_int_id_subquery}",
            f"DELETE FROM realisations WHERE event_int_id = {event_int_id_subquery}",
            "DELETE FROM events WHERE event_id = ?",
        ]
        for statement in statements:
            self.con.raw_sql(statement, parameters=[event_id])

    def _grid(self, table: str, index_col: str, value_col: str) -> np.ndarray:
        """Return the period or frequency grid, in index order."""
        df = self.con.table(table).to_pandas().sort_values(index_col)
        return df[value_col].to_numpy(dtype=float)

    def _extend_frequencies(self, frequencies: np.ndarray) -> np.ndarray:
        """Add any missing frequencies to the grid, moving stored FAS onto the new grid.

        The grid becomes the sorted union of the current grid and `frequencies`.
        Stored `FAS`/`FAS_sigma` arrays get NaN at the added frequencies.

        Parameters
        ----------
        frequencies : np.ndarray
            Frequencies, in Hz, that need a place on the grid.

        Returns
        -------
        np.ndarray
            0-based position of each of `frequencies` on the (possibly extended) grid.
        """
        current = self._grid("frequencies", "freq_index", "frequency")
        positions = _match_grid(frequencies, current)
        added = frequencies[positions < 0]
        if not added.size:
            return positions

        union = np.sort(np.concatenate([current, added]))
        # 1-based old index of each union frequency, 0 where it is new
        old_index = np.zeros(len(union), dtype=int)
        old_index[_match_grid(current, union)] = np.arange(1, len(current) + 1)
        old_list = "[" + ",".join(str(i) for i in old_index) + "]::INTEGER[]"

        def remap(column: str) -> str:
            """
            SQL moving one FAS list column onto the union grid.

            Parameters
            ----------
            column : str
                Name of the FAS list column.

            Returns
            -------
            str
                SQL expression for the remapped list.
            """
            return (
                f"CASE WHEN {column} IS NULL THEN NULL ELSE list_transform({old_list}, "
                f"j -> CASE WHEN j > 0 THEN {column}[j] ELSE 'nan'::FLOAT END) END"
            )

        self.con.raw_sql("BEGIN TRANSACTION")
        try:
            self.con.raw_sql(
                f"UPDATE fas_ims SET FAS = {remap('FAS')}, FAS_sigma = {remap('FAS_sigma')}"
            )
            self.con.raw_sql("DELETE FROM frequencies")
            self._insert(
                "frequencies",
                pd.DataFrame(
                    {"freq_index": range(1, len(union) + 1), "frequency": union}
                ),
            )
            self.con.raw_sql(
                "UPDATE db_meta SET value = ? WHERE key = 'n_frequencies'",
                parameters=[str(len(union))],
            )
            self.con.raw_sql("COMMIT")
        except Exception:
            self.con.raw_sql("ROLLBACK")
            raise
        logger.info(
            "extended the frequency grid of %s from %d to %d frequencies",
            self.path,
            len(current),
            len(union),
        )
        return _match_grid(frequencies, union)

    def _ims_by_record(
        self, table: str, column: str, record_int_ids: np.ndarray, width: int
    ) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
        """Return one array IM table (and its sigma) as matrices aligned to `record_int_ids`.

        Parameters
        ----------
        table : str
            `"psa_ims"` or `"fas_ims"`.
        column : str
            `"pSA"` or `"FAS"`.
        record_int_ids : np.ndarray
            Records to return rows for, in order.
        width : int
            Grid length (number of periods or frequencies).

        Returns
        -------
        tuple of np.ndarray
            `(values, sigma, has_sigma)`: `values` and `sigma` shaped
            `(len(record_int_ids), width)` with NaN rows for records missing from the
            table (`values` is None when no record has a row), and `has_sigma` a bool per
            record that has a sigma array.
        """
        values = np.full((len(record_int_ids), width), np.nan)
        sigma = np.full((len(record_int_ids), width), np.nan)
        has_sigma = np.zeros(len(record_int_ids), dtype=bool)
        with self._releasing_memtables():
            rows = (
                self.con.table(table)
                .semi_join(
                    ibis.memtable({"record_int_id": record_int_ids}), "record_int_id"
                )
                .to_pandas()
                .set_index("record_int_id")
            )
        if rows.empty:
            return None, sigma, has_sigma
        position = pd.Series(np.arange(len(record_int_ids)), index=record_int_ids)
        positions = position.loc[rows.index].to_numpy()
        for ix, row_values, row_sigma in zip(
            positions, rows[column], rows[f"{column}_sigma"], strict=True
        ):
            values[ix] = np.asarray(row_values, dtype=float)
            if isinstance(row_sigma, list | np.ndarray) and len(row_sigma):
                sigma[ix] = np.asarray(row_sigma, dtype=float)
                has_sigma[ix] = True
        return values, sigma, has_sigma

    def merge_from(self, other: "IMDB", replace: bool = True) -> list[str]:
        """Copy every event of another IMDB into this one, with everything derived from it.

        Copies the events, their realisations, site-event distances, records and IMs.
        Sites are matched by `site_id`: new sites are added, and existing ones take
        `other`'s values where `other` has them. A NULL in `other` keeps this database's
        value, since a shared site is referenced by other events here too. Both databases
        must share the same period grid, and `other`'s components must all be in this
        database. Frequency grids may differ: this grid grows to the union of both, so
        merged (and replaced) events keep all their FAS values, with NaN at frequencies
        an event doesn't have.

        Not atomic as a whole (`add_records` commits its own transaction), so merge into a
        copy of the target and swap it in once `validate` passes.

        Parameters
        ----------
        other : IMDB
            An open database to copy from (read-only is fine).
        replace : bool
            Delete events that already exist here before copying them, by default True.
            When False, an event that already exists is an error.

        Returns
        -------
        list of str
            The merged event ids.

        Raises
        ------
        ValueError
            If the period grids or components don't match, or an event already exists here and
            `replace` is False.
        """
        # pSA arrays are indexed by the period grid, so it must match exactly
        periods = other._grid("periods", "period_index", "period")
        if not np.array_equal(periods, self._grid("periods", "period_index", "period")):
            raise ValueError(
                "period grids differ, can't merge pSA between these databases"
            )
        unknown = set(other.db_meta["components"].split(",")) - set(
            self.db_meta["components"].split(",")
        )
        if unknown:
            raise ValueError(f"components not in this database: {sorted(unknown)}")

        events = other.get_events().reset_index()
        event_ids = events["event_id"].tolist()
        existing = sorted(set(event_ids) & set(self.get_events().index))
        if existing and not replace:
            raise ValueError(f"events already in this database: {existing}")

        # FAS grids may differ (e.g. cut at each run's Nyquist frequency): extend this
        # grid to hold all of `other`'s frequencies, so merged events keep every value
        frequencies = other._grid("frequencies", "freq_index", "frequency")
        freq_positions = self._extend_frequencies(frequencies)
        n_frequencies = int(self.db_meta["n_frequencies"])

        for event_id in existing:
            self.delete_event(event_id)

        # Sites: add new ones, update existing ones in place without letting a missing
        # incoming value (NULL) erase a known one
        sites = other.get_sites().reset_index().drop(columns="site_int_id")
        sites = sites[[c for c in sites.columns if c in self._columns("sites")]]
        known = sites["site_id"].isin(self.get_sites().index)
        if (~known).any():
            self.add_sites(sites[~known])
        if known.any():
            # The underlying duckdb connection, to UPDATE ... FROM a DataFrame
            raw = self.con.con
            raw.register("_merge_sites", sites[known])
            set_clause = ", ".join(
                f"{c} = COALESCE(m.{c}, sites.{c})"
                for c in sites.columns
                if c != "site_id"
            )
            try:
                raw.execute(
                    f"UPDATE sites SET {set_clause} FROM _merge_sites m WHERE sites.site_id = m.site_id"
                )
            finally:
                raw.unregister("_merge_sites")

        self.add_events(events.drop(columns="event_int_id"))
        event_id_by_int = events.set_index("event_int_id")["event_id"]
        realisations = other.get_realisations().reset_index()
        realisations["event_id"] = event_id_by_int.loc[
            realisations["event_int_id"]
        ].to_numpy()
        self.add_realisations(realisations.drop(columns=["rel_int_id", "event_int_id"]))

        site_event = other.get_site_event(event_ids=event_ids)
        if not site_event.empty:
            self.add_site_event(site_event)

        records = other.get_records(event_ids=event_ids)
        if records.empty:
            return event_ids
        record_int_ids = records.index.to_numpy()
        scalars = other.get_scalars(sigma=True, event_ids=event_ids)
        has_scalars = np.isin(record_int_ids, scalars.index.to_numpy())
        records = records.join(scalars, how="left")
        scalar_cols = list(scalars.columns)
        psa, psa_sigma, has_psa_sigma = other._ims_by_record(
            "psa_ims", "pSA", record_int_ids, len(periods)
        )
        fas, fas_sigma, has_fas_sigma = other._ims_by_record(
            "fas_ims", "FAS", record_int_ids, len(frequencies)
        )
        if fas is not None:
            # Place `other`'s FAS on this grid, NaN where it has no value
            on_grid = np.full((len(record_int_ids), n_frequencies), np.nan)
            on_grid[:, freq_positions] = fas
            fas = on_grid
            on_grid = np.full((len(record_int_ids), n_frequencies), np.nan)
            on_grid[:, freq_positions] = fas_sigma
            fas_sigma = on_grid

        # Insert records in groups that share which IM rows they have, so each copy
        # matches its source exactly: no empty scalars rows, no sigma on simulated records
        groups = np.stack([has_scalars, has_psa_sigma, has_fas_sigma], axis=1)
        for key in np.unique(groups, axis=0):
            with_scalars, with_psa_sigma, with_fas_sigma = (bool(v) for v in key)
            ix = np.flatnonzero((groups == key).all(axis=1))
            df = records.iloc[ix].reset_index(drop=True).drop(columns="event_id")
            if not with_scalars:
                df = df.drop(columns=scalar_cols)
            else:
                sigma_cols = [c for c in scalar_cols if c.endswith("_sigma")]
                df = df.drop(columns=[c for c in sigma_cols if df[c].isna().all()])
            self.add_records(
                df,
                pSA=None if psa is None else psa[ix],
                FAS=None if fas is None else fas[ix],
                pSA_sigma=psa_sigma[ix] if with_psa_sigma and psa is not None else None,
                FAS_sigma=fas_sigma[ix] if with_fas_sigma and fas is not None else None,
            )
        logger.info(
            "merged %d event(s) from %s into %s", len(event_ids), other.path, self.path
        )
        return event_ids

    def validate(self) -> list[str]:
        """Check the invariants the schema itself cannot enforce: unique ids, valid FKs.

        Returns
        -------
        list of str
            One entry per problem found; empty if the database is consistent.
        """
        problems = []
        for table in ("records", "psa_ims", "fas_ims", "scalars_ims"):
            t = self.con.table(table)
            n_rows = t.count().to_pandas()
            n_unique = t.record_int_id.nunique().to_pandas()
            if n_rows != n_unique:
                problems.append(
                    f"{table}: record_int_id is not unique ({n_rows} rows, {n_unique} unique)"
                )

        records = self.con.table("records")
        fks = {
            "rel_int_id": self.con.table("realisations").rel_int_id,
            "site_int_id": self.con.table("sites").site_int_id,
            "event_int_id": self.con.table("events").event_int_id,
        }
        for col, valid in fks.items():
            n = records.filter(~records[col].isin(valid)).count().to_pandas()
            if n:
                problems.append(f"records: {n} rows with an unknown {col}")

        rel_events = self.con.table("realisations").select(
            "rel_int_id", rel_event_int_id="event_int_id"
        )
        joined = records.join(rel_events, "rel_int_id")
        n = (
            joined.filter(joined.event_int_id != joined.rel_event_int_id)
            .count()
            .to_pandas()
        )
        if n:
            problems.append(
                f"records: {n} rows whose event_int_id disagrees with their realisation"
            )

        site_event = self.con.table("site_event")
        for col in ("site_int_id", "event_int_id"):
            n = site_event.filter(~site_event[col].isin(fks[col])).count().to_pandas()
            if n:
                problems.append(f"site_event: {n} rows with an unknown {col}")

        n = (
            site_event.group_by(["site_int_id", "event_int_id"])
            .aggregate(n=site_event.count())
            .filter(_.n > 1)
            .count()
            .to_pandas()
        )
        if n:
            problems.append(
                f"site_event: {n} duplicate (site_int_id, event_int_id) keys"
            )

        for table in ("psa_ims", "fas_ims", "scalars_ims"):
            t = self.con.table(table)
            n = (
                t.filter(~t.record_int_id.isin(records.record_int_id))
                .count()
                .to_pandas()
            )
            if n:
                problems.append(f"{table}: {n} rows with an unknown record_int_id")

        bad_gmm_key = (
            records.filter(
                ((records.kind == "gmm") & records.gmm_key.isnull())
                | ((records.kind != "gmm") & records.gmm_key.notnull())
            )
            .count()
            .to_pandas()
        )
        if bad_gmm_key:
            problems.append(
                f"records: {bad_gmm_key} rows with gmm_key inconsistent with kind"
            )

        kind_by_record = records.select("record_int_id", "kind")
        sigma_cols = [
            ("psa_ims", "pSA_sigma"),
            ("fas_ims", "FAS_sigma"),
            *[
                ("scalars_ims", f"{im}_sigma")
                for im in schema.SCALAR_IMS
                if f"{im}_sigma" in self._columns("scalars_ims")
            ],
        ]
        for table, col in sigma_cols:
            joined = self.con.table(table).join(kind_by_record, "record_int_id")
            n = (
                joined.filter((joined.kind != "gmm") & joined[col].notnull())
                .count()
                .to_pandas()
            )
            if n:
                problems.append(f"{table}.{col}: {n} rows populated for kind != 'gmm'")

        return problems

    # ---- read -------------------------------------------------------------

    def get_events(self) -> pd.DataFrame:
        """Return all events, indexed by `event_id`.

        Returns
        -------
        pd.DataFrame
            One row per event.
        """
        return self.con.table("events").to_pandas().set_index("event_id")

    def get_realisations(self) -> pd.DataFrame:
        """Return all realisations, indexed by `rel_id`.

        Returns
        -------
        pd.DataFrame
            One row per realisation.
        """
        return self.con.table("realisations").to_pandas().set_index("rel_id")

    def get_sites(self) -> pd.DataFrame:
        """Return all sites, indexed by `site_id`.

        Returns
        -------
        pd.DataFrame
            One row per site.
        """
        return self.con.table("sites").to_pandas().set_index("site_id")

    def get_site_event(
        self,
        event_ids: list[str] | None = None,
        site_ids: list[str] | None = None,
        max_rrup: float | None = None,
    ) -> pd.DataFrame:
        """Return site-event distance rows.

        Parameters
        ----------
        event_ids : list of str, optional
            Only these events.
        site_ids : list of str, optional
            Only these sites.
        max_rrup : float, optional
            Only rows with `rrup` at most this value.

        Returns
        -------
        pd.DataFrame
            One row per (site, event), with `site_id` and `event_id` columns.
        """
        sites = self.con.table("sites").select("site_int_id", "site_id")
        events = self.con.table("events").select("event_int_id", "event_id")
        t = (
            self.con.table("site_event")
            .join(sites, "site_int_id")
            .join(events, "event_int_id")
        )
        if event_ids is not None:
            t = t.filter(t.event_id.isin(event_ids))
        if site_ids is not None:
            t = t.filter(t.site_id.isin(site_ids))
        if max_rrup is not None:
            t = t.filter(t.rrup <= max_rrup)
        return t.drop("site_int_id", "event_int_id").to_pandas()

    def get_records(
        self,
        event_ids: list[str] | None = None,
        rel_ids: list[str] | None = None,
        site_ids: list[str] | None = None,
        component: str | None = None,
        kind: str | None = None,
        gmm_key: str | None = None,
        record_int_ids: list[int] | None = None,
    ) -> pd.DataFrame:
        """Return record identity rows.

        Parameters
        ----------
        event_ids : list of str, optional
            Only records for these events.
        rel_ids : list of str, optional
            Only records for these realisations.
        site_ids : list of str, optional
            Only records for these sites.
        component : str, optional
            Only records with this component.
        kind : str, optional
            Only records of this kind (one of `schema.RECORD_KINDS`).
        gmm_key : str, optional
            Only records from this GMM.
        record_int_ids : list of int, optional
            Only these `record_int_id` values.

        Returns
        -------
        pd.DataFrame
            Indexed by `record_int_id`, with `event_id`, `rel_id`, `site_id`,
            `component`, `kind` and `gmm_key` columns.
        """
        with self._releasing_memtables():
            return (
                self._records(
                    event_ids,
                    rel_ids,
                    site_ids,
                    component,
                    kind,
                    gmm_key,
                    record_int_ids,
                )
                .to_pandas()
                .set_index("record_int_id")
            )

    def _records(
        self,
        event_ids: list[str] | None = None,
        rel_ids: list[str] | None = None,
        site_ids: list[str] | None = None,
        component: str | None = None,
        kind: str | None = None,
        gmm_key: str | None = None,
        record_int_ids: list[int] | None = None,
    ) -> ibis.Table:
        """The unexecuted `get_records` query, for the IM readers to semi-join against.

        Keeping it lazy lets DuckDB do the filtering as a join, rather than
        materialising every `record_int_id` into a (slow to compile) `IN` list.
        """
        events = self.con.table("events").select("event_int_id", "event_id")
        realisations = self.con.table("realisations").select("rel_int_id", "rel_id")
        sites = self.con.table("sites").select("site_int_id", "site_id")
        t = (
            self.con.table("records")
            .join(events, "event_int_id")
            .join(realisations, "rel_int_id")
            .join(sites, "site_int_id")
        )
        if event_ids is not None:
            t = t.filter(t.event_id.isin(event_ids))
        if rel_ids is not None:
            t = t.filter(t.rel_id.isin(rel_ids))
        if site_ids is not None:
            t = t.filter(t.site_id.isin(site_ids))
        if component is not None:
            t = t.filter(t.component == component)
        if kind is not None:
            t = t.filter(t.kind == kind)
        if gmm_key is not None:
            t = t.filter(t.gmm_key == gmm_key)
        if record_int_ids is not None:
            ids = ibis.memtable({"record_int_id": list(record_int_ids)})
            t = t.semi_join(ids, "record_int_id")
        return t.select(
            "record_int_id",
            "event_id",
            "rel_id",
            "site_id",
            "component",
            "kind",
            "gmm_key",
        )

    def get_psa(
        self,
        periods: list[float] | None = None,
        sigma: bool = False,
        **filters: Any,
    ) -> pd.DataFrame:
        """Return response spectral acceleration.

        Parameters
        ----------
        periods : list of float, optional
            Periods to return, in seconds. Defaults to every period on the grid.
        sigma : bool
            Also return each period's ln-space total sigma, as `<period>_sigma`
            columns.
        **filters
            Passed to `get_records` to select which records to return.

        Returns
        -------
        pd.DataFrame
            Indexed by `record_int_id`, one column per requested period.
        """
        period_index = (
            self.con.table("periods").to_pandas().set_index("period")["period_index"]
        )
        if periods is None:
            periods = period_index.index.tolist()
        with self._releasing_memtables():
            t = self.con.table("psa_ims").semi_join(
                self._records(**filters).select("record_int_id"), "record_int_id"
            )
            cols = {str(p): t.pSA[int(period_index.loc[p]) - 1] for p in periods}
            if sigma:
                cols.update(
                    {
                        f"{p}_sigma": t.pSA_sigma[int(period_index.loc[p]) - 1]
                        for p in periods
                    }
                )
            return (
                t.select(record_int_id=t.record_int_id, **cols)
                .to_pandas()
                .set_index("record_int_id")
            )

    def get_fas(
        self,
        frequencies: list[float] | None = None,
        sigma: bool = False,
        **filters: Any,
    ) -> pd.DataFrame:
        """Return Fourier amplitude spectra.

        Parameters
        ----------
        frequencies : list of float, optional
            Frequencies to return, in Hz. Defaults to every frequency on the grid.
        sigma : bool
            Also return each frequency's ln-space total sigma, as `<frequency>_sigma`
            columns.
        **filters
            Passed to `get_records` to select which records to return.

        Returns
        -------
        pd.DataFrame
            Indexed by `record_int_id`, one column per requested frequency.
        """
        freq_index = (
            self.con.table("frequencies")
            .to_pandas()
            .set_index("frequency")["freq_index"]
        )
        if frequencies is None:
            frequencies = freq_index.index.tolist()
        with self._releasing_memtables():
            t = self.con.table("fas_ims").semi_join(
                self._records(**filters).select("record_int_id"), "record_int_id"
            )
            cols = {str(f): t.FAS[int(freq_index.loc[f]) - 1] for f in frequencies}
            if sigma:
                cols.update(
                    {
                        f"{f}_sigma": t.FAS_sigma[int(freq_index.loc[f]) - 1]
                        for f in frequencies
                    }
                )
            return (
                t.select(record_int_id=t.record_int_id, **cols)
                .to_pandas()
                .set_index("record_int_id")
            )

    def get_scalars(
        self, ims: list[str] | None = None, sigma: bool = False, **filters: Any
    ) -> pd.DataFrame:
        """Return scalar intensity measures.

        Parameters
        ----------
        ims : list of str, optional
            Which scalar IMs to return. Defaults to every IM in
            `schema.SCALAR_IMS` that this database has a column for (databases
            from older schema versions lack some, e.g. `MMI`).
        sigma : bool
            Also return each IM's total sigma, as `<IM>_sigma` columns. These
            are ln-space, except `MMI_sigma`, which is in intensity units
            because MMI is modelled as normal, not lognormal.
        **filters
            Passed to `get_records` to select which records to return.

        Returns
        -------
        pd.DataFrame
            Indexed by `record_int_id`, one column per requested IM.
        """
        ims = ims or [
            im for im in schema.SCALAR_IMS if im in self._columns("scalars_ims")
        ]
        cols = [*ims, *([f"{im}_sigma" for im in ims] if sigma else [])]
        with self._releasing_memtables():
            t = self.con.table("scalars_ims").semi_join(
                self._records(**filters).select("record_int_id"), "record_int_id"
            )
            return (
                t.select("record_int_id", *cols).to_pandas().set_index("record_int_id")
            )
