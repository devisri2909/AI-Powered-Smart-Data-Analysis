import re
import pandas as pd

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


class DatabaseConnection:

    def __init__(
        self,
        host,
        user,
        password,
        database,
        port=3306
    ):
        self.host = host
        self.user = user
        self.password = password
        self.database = database
        self.port = int(port)
        self.engine = None

    def connect(self):

        connection_url = URL.create(
            drivername="mysql+pymysql",
            username=self.user,
            password=self.password,
            host=self.host,
            port=self.port,
            database=self.database
        )

        self.engine = create_engine(
            connection_url,
            pool_pre_ping=True
        )

        with self.engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        return self.engine

    def create_database(self):

        if not re.fullmatch(r"[A-Za-z0-9_]+", self.database):
            raise ValueError("Invalid database name.")

        connection_url = URL.create(
            drivername="mysql+pymysql",
            username=self.user,
            password=self.password,
            host=self.host,
            port=self.port
        )

        temporary_engine = create_engine(
            connection_url,
            pool_pre_ping=True
        )

        try:
            with temporary_engine.connect() as connection:
                connection.execute(
                    text(
                        f"CREATE DATABASE IF NOT EXISTS `{self.database}`"
                    )
                )
        finally:
            temporary_engine.dispose()

        return True

    def save_dataframe(self, dataframe, table_name):

        if self.engine is None:
            raise ConnectionError("Please connect to the database first.")

        if not re.fullmatch(r"[A-Za-z0-9_]+", table_name):
            raise ValueError("Invalid table name.")

        dataframe.to_sql(
            name=table_name,
            con=self.engine,
            if_exists="replace",
            index=False
        )

        return True

    def read_dataframe(self, table_name):

        if self.engine is None:
            raise ConnectionError("Please connect to the database first.")

        if not re.fullmatch(r"[A-Za-z0-9_]+", table_name):
            raise ValueError("Invalid table name.")

        query = f"SELECT * FROM `{table_name}`"

        return pd.read_sql(
            text(query),
            con=self.engine
        )

    def get_tables(self):

        if self.engine is None:
            raise ConnectionError("Please connect to the database first.")

        query = text("SHOW TABLES")

        with self.engine.connect() as connection:
            result = connection.execute(query)

            return [row[0] for row in result.fetchall()]

    def close_connection(self):

        if self.engine is not None:
            self.engine.dispose()
            self.engine = None

        return True