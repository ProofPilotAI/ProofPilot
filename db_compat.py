import os
import sqlite3 as _sqlite3

_USE_POSTGRES = bool(os.environ.get("DATABASE_URL"))

if _USE_POSTGRES:
    import psycopg
    from psycopg.rows import tuple_row


    class HybridRow:
        def __init__(self, columns, values):
            self._columns = list(columns)
            self._values = tuple(values)
            self._mapping = dict(zip(self._columns, self._values))

        def __getitem__(self, key):
            if isinstance(key, int):
                return self._values[key]
            return self._mapping[key]

        def __iter__(self):
            return iter(self._values)

        def __len__(self):
            return len(self._values)

        def keys(self):
            return self._columns


    def hybrid_row_factory(cursor):
        columns = [column.name for column in cursor.description] if cursor.description is not None else []

        def make_row(values):
            return HybridRow(columns, values)

        return make_row


    class Connection:
        def __init__(self, connection):
            self._connection = connection

        @property
        def row_factory(self):
            return self._connection.row_factory

        @row_factory.setter
        def row_factory(self, value):
            self._connection.row_factory = hybrid_row_factory

        def execute(self, sql, parameters=()):
            sql = sql.replace("?", "%s")
            return self._connection.execute(sql, parameters)

        def commit(self):
            self._connection.commit()

        def rollback(self):
            self._connection.rollback()

        def close(self):
            self._connection.close()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            try:
                if exc_type is None:
                    self.commit()
                else:
                    self.rollback()
            finally:
                self.close()
            return False


    def connect(database=None, **kwargs):
        connection = psycopg.connect(
            os.environ["DATABASE_URL"],
            row_factory=tuple_row
        )
        return Connection(connection)


    Row = hybrid_row_factory
    IntegrityError = psycopg.IntegrityError

else:
    connect = _sqlite3.connect
    Row = _sqlite3.Row
    IntegrityError = _sqlite3.IntegrityError


class SQLiteFacade:
    connect = staticmethod(connect)
    Row = Row
    IntegrityError = IntegrityError


sqlite3 = SQLiteFacade()
