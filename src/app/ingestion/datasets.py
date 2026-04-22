from enum import Enum
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

from .request_core import fetch_dataset

DS_PATH = Path("data") / "datasets"

SEEDS_DS_PATH = DS_PATH / "seeds.csv"
MALL_CUSTOMERS_DS_PATH = DS_PATH / "mall_customers.csv"
WINE_DS_PATH = DS_PATH / "wine.csv"
INDICATORS_DS_PATH = DS_PATH / "country_indicators.csv"


class MissingPolicy(Enum):
    DROP = "drop"
    MEAN = "mean"


class DatasetGH(Enum):
    SEEDS = "seeds"
    MALL_CUSTOMERS = "mall_customers"
    WINE = "wine"


class DatasetLocal(Enum):
    COUNTRY_INDICATORS = "country_indicators"
    MOONS = "moons"


def apply_missing_policy(df: pd.DataFrame, on_missing: MissingPolicy) -> pd.DataFrame:
    if on_missing == MissingPolicy.DROP:
        df_clean = df.dropna()
    elif on_missing == MissingPolicy.MEAN:
        column_means = df.mean()
        df_clean = df.fillna(value=column_means)
    else:
        raise ValueError(f"Unsupported missing policy: {on_missing}")

    return df_clean


class GitHubDataset:
    DS_URL_MAP: dict[DatasetGH, str] = {
        DatasetGH.SEEDS: "https://raw.githubusercontent.com/selva86/datasets/master/seeds.csv",
        DatasetGH.MALL_CUSTOMERS: "https://raw.githubusercontent.com/selva86/datasets/master/Mall_Customers_Int.csv",
        DatasetGH.WINE: "https://raw.githubusercontent.com/shrikant-temburwar/Wine-Quality-Dataset/master/winequality-red.csv",
    }
    DS_PATH_MAP: dict[DatasetGH, Path] = {
        DatasetGH.SEEDS: SEEDS_DS_PATH,
        DatasetGH.MALL_CUSTOMERS: MALL_CUSTOMERS_DS_PATH,
        DatasetGH.WINE: WINE_DS_PATH,
    }

    def __init__(self):
        raise TypeError("This is a static utility class and cannot be instantiated.")

    @classmethod
    def to_numpy(
        cls, ds_type: DatasetGH, on_missing: MissingPolicy
    ) -> tuple[np.ndarray, list[str]]:
        url = cls.DS_URL_MAP[ds_type]
        path = cls.DS_PATH_MAP[ds_type]

        if path.is_file() and path.stat().st_size != 0:
            df = pd.read_csv(path)
            print(f"{ds_type.value} read")
            df = apply_missing_policy(df, on_missing)
            scaler = StandardScaler()
            arr_scaled = scaler.fit_transform(df)
            return arr_scaled, df.columns.to_list()

        path.parent.mkdir(parents=True, exist_ok=True)

        response = fetch_dataset(url)
        if ds_type == DatasetGH.WINE:
            df = pd.read_csv(StringIO(response.text), delimiter=";")
        else:
            df = pd.read_csv(StringIO(response.text), delimiter=",")

        if ds_type == DatasetGH.MALL_CUSTOMERS:
            df = df.drop(columns=["CustomerID", "Genre", "Age"])

        df.to_csv(path, index=False)
        print(f"{ds_type.value} downloaded")
        df = apply_missing_policy(df, on_missing)
        labels = df.columns.to_list()
        scaler = StandardScaler()
        arr_scaled = scaler.fit_transform(df)

        return arr_scaled, labels


class CountryIndicators:
    INDICATORS = ["NY.GDP.PCAP.CD", "SP.DYN.LE00.IN", "SH.DYN.MORT", "SP.DYN.TFRT.IN"]
    INDICATORS_MAP: dict[str, str] = {
        "NY.GDP.PCAP.CD": "GDP",
        "SP.DYN.LE00.IN": "life_expectancy",
        "SH.DYN.MORT": "mortality_rate",
        "SP.DYN.TFRT.IN": "fertility_rate",
    }
    PARAMETERS = {"date": "2022", "format": "json", "per_page": "300"}

    COUNTRIES: set[str] = {
        "ABW",
        "AFG",
        "AGO",
        "ALB",
        "AND",
        "ARE",
        "ARG",
        "ARM",
        "ASM",
        "ATG",
        "AUS",
        "AUT",
        "AZE",
        "BDI",
        "BEL",
        "BEN",
        "BFA",
        "BGD",
        "BGR",
        "BHR",
        "BHS",
        "BIH",
        "BLR",
        "BLZ",
        "BMU",
        "BOL",
        "BRA",
        "BRB",
        "BRN",
        "BTN",
        "BWA",
        "CAF",
        "CAN",
        "CHE",
        "CHI",
        "CHL",
        "CHN",
        "CIV",
        "CMR",
        "COD",
        "COG",
        "COL",
        "COM",
        "CPV",
        "CRI",
        "CUB",
        "CUW",
        "CYM",
        "CYP",
        "CZE",
        "DEU",
        "DJI",
        "DMA",
        "DNK",
        "DOM",
        "DZA",
        "ECU",
        "EGY",
        "ERI",
        "ESP",
        "EST",
        "ETH",
        "FIN",
        "FJI",
        "FRA",
        "FRO",
        "FSM",
        "GAB",
        "GBR",
        "GEO",
        "GHA",
        "GIB",
        "GIN",
        "GMB",
        "GNB",
        "GNQ",
        "GRC",
        "GRD",
        "GRL",
        "GTM",
        "GUM",
        "GUY",
        "HKG",
        "HND",
        "HRV",
        "HTI",
        "HUN",
        "IDN",
        "IMN",
        "IND",
        "IRL",
        "IRN",
        "IRQ",
        "ISL",
        "ISR",
        "ITA",
        "JAM",
        "JOR",
        "JPN",
        "KAZ",
        "KEN",
        "KGZ",
        "KHM",
        "KIR",
        "KNA",
        "KOR",
        "KWT",
        "LAO",
        "LBN",
        "LBR",
        "LBY",
        "LCA",
        "LIE",
        "LKA",
        "LSO",
        "LTU",
        "LUX",
        "LVA",
        "MAC",
        "MAF",
        "MAR",
        "MCO",
        "MDA",
        "MDG",
        "MDV",
        "MEX",
        "MHL",
        "MKD",
        "MLI",
        "MLT",
        "MMR",
        "MNE",
        "MNG",
        "MNP",
        "MOZ",
        "MRT",
        "MUS",
        "MWI",
        "MYS",
        "NAM",
        "NCL",
        "NER",
        "NGA",
        "NIC",
        "NLD",
        "NOR",
        "NPL",
        "NRU",
        "NZL",
        "OMN",
        "PAK",
        "PAN",
        "PER",
        "PHL",
        "PLW",
        "PNG",
        "POL",
        "PRI",
        "PRK",
        "PRT",
        "PRY",
        "PSE",
        "PYF",
        "QAT",
        "ROU",
        "RUS",
        "RWA",
        "SAU",
        "SDN",
        "SEN",
        "SGP",
        "SLB",
        "SLE",
        "SLV",
        "SMR",
        "SOM",
        "SRB",
        "SSD",
        "STP",
        "SUR",
        "SVK",
        "SVN",
        "SWE",
        "SWZ",
        "SXM",
        "SYC",
        "SYR",
        "TCA",
        "TCD",
        "TGO",
        "THA",
        "TJK",
        "TKM",
        "TLS",
        "TON",
        "TTO",
        "TUN",
        "TUR",
        "TUV",
        "TZA",
        "UGA",
        "UKR",
        "URY",
        "USA",
        "UZB",
        "VCT",
        "VEN",
        "VGB",
        "VIR",
        "VNM",
        "VUT",
        "WSM",
        "XKX",
        "YEM",
        "ZAF",
        "ZMB",
        "ZWE",
    }

    def __init__(self):
        raise TypeError("This is a static utility class and cannot be instantiated.")

    @classmethod
    def to_numpy(cls, on_missing: MissingPolicy) -> tuple[np.ndarray, list[str]]:
        if INDICATORS_DS_PATH.is_file() and INDICATORS_DS_PATH.stat().st_size != 0:
            df = pd.read_csv(INDICATORS_DS_PATH)
            print("indicators read")
            df = apply_missing_policy(df, on_missing)
            scaler = StandardScaler()
            arr_scaled = scaler.fit_transform(df)
            return arr_scaled, df.columns.to_list()

        INDICATORS_DS_PATH.parent.mkdir(parents=True, exist_ok=True)

        all_dfs = []
        for indicator in cls.INDICATORS:
            url = f"https://api.worldbank.org/v2/country/all/indicator/{indicator}"
            response = fetch_dataset(url, cls.PARAMETERS)
            resp_norm = pd.json_normalize(response.json()[1])
            df = resp_norm[["countryiso3code", "indicator.id", "value"]]
            df = df[df["countryiso3code"].isin(cls.COUNTRIES)]
            all_dfs.append(df)

        long_df = pd.concat(all_dfs, ignore_index=True)
        long_df["countryiso3code"] = long_df["countryiso3code"].replace("", pd.NA)
        long_df = long_df.dropna(subset=["countryiso3code"])
        wide_df = long_df.pivot(
            index="countryiso3code", columns="indicator.id", values="value"
        )
        wide_df = wide_df.rename(columns=cls.INDICATORS_MAP)
        wide_df.to_csv(INDICATORS_DS_PATH, index=False)
        print("indicators downloaded")
        wide_df = apply_missing_policy(wide_df, on_missing)

        scaler = StandardScaler()
        arr_scaled = scaler.fit_transform(wide_df)
        labels = wide_df.columns.to_list()

        return arr_scaled, labels


def moons_to_numpy(seed: int) -> tuple[np.ndarray, list[str]]:
    ds, _ = make_moons(n_samples=200, noise=0.1, random_state=seed)

    return ds, ["x", "y"]


def load_dataset(
    ds_type: DatasetGH | DatasetLocal, on_missing: MissingPolicy, seed: int
) -> tuple[np.ndarray, list[str]]:
    if isinstance(ds_type, DatasetGH):
        X, feature_names = GitHubDataset.to_numpy(ds_type, on_missing)
    elif ds_type == DatasetLocal.COUNTRY_INDICATORS:
        X, feature_names = CountryIndicators.to_numpy(on_missing)
    elif ds_type == DatasetLocal.MOONS:
        X, feature_names = moons_to_numpy(seed)
    else:
        raise ValueError(f"Unsupported dataset type: {ds_type.value}")

    return X, feature_names
