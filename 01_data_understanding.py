import pandas as pd

# Membaca dataset
file_path = "dataset/Online Retail.xlsx"
df = pd.read_excel(file_path, engine="openpyxl")

# 1. Informasi dasar dataset
print("=" * 50)
print("INFORMASI DATASET ONLINE RETAIL")
print("=" * 50)

print("\nUkuran dataset:")
print(df.shape)

print("\nLima data pertama:")
print(df.head())

print("\nInformasi tipe data:")
print(df.info())

# 2. Statistik deskriptif
print("\nStatistik deskriptif:")
print(df.describe(include="all"))

# 3. Pemeriksaan missing values
print("\nJumlah missing values:")
print(df.isnull().sum())

# 4. Pemeriksaan data duplikat
print("\nJumlah baris duplikat:")
print(df.duplicated().sum())

# 5. Pemeriksaan jumlah transaksi
print("\nJumlah invoice unik:")
print(df["InvoiceNo"].nunique())

print("\nJumlah produk unik:")
print(df["StockCode"].nunique())

print("\nJumlah negara:")
print(df["Country"].nunique())

print("\nProses Data Understanding selesai.")

# 6. Pemeriksaan transaksi tidak normal
print("\n" + "=" * 50)
print("PEMERIKSAAN TRANSAKSI TIDAK NORMAL")
print("=" * 50)

# Invoice pembatalan biasanya diawali huruf C
cancelled = df["InvoiceNo"].astype(str).str.startswith("C")

print("\nJumlah baris invoice pembatalan:")
print(cancelled.sum())

print("\nJumlah baris Quantity negatif:")
print((df["Quantity"] < 0).sum())

print("\nJumlah baris Quantity nol:")
print((df["Quantity"] == 0).sum())

print("\nJumlah baris UnitPrice negatif:")
print((df["UnitPrice"] < 0).sum())

print("\nJumlah baris UnitPrice nol:")
print((df["UnitPrice"] == 0).sum())

print("\nJumlah baris tanpa CustomerID:")
print(df["CustomerID"].isnull().sum())

print("\nJumlah baris tanpa Description:")
print(df["Description"].isnull().sum())


# 7. Analisis lebih lanjut data tidak normal
print("\n" + "=" * 50)
print("ANALISIS DETAIL DATA TIDAK NORMAL")
print("=" * 50)

cancelled = df["InvoiceNo"].astype(str).str.startswith("C")
negative_qty = df["Quantity"] < 0
negative_price = df["UnitPrice"] < 0
zero_price = df["UnitPrice"] == 0
missing_desc = df["Description"].isnull()

# Memeriksa irisan antar-kondisi
print("\nJumlah invoice pembatalan DAN Quantity negatif:")
print((cancelled & negative_qty).sum())

print("\nQuantity negatif tetapi bukan invoice pembatalan:")
print((negative_qty & ~cancelled).sum())

print("\nUnitPrice negatif:")
print(df.loc[negative_price, [
    "InvoiceNo", "StockCode", "Description",
    "Quantity", "UnitPrice"
]])

print("\nContoh transaksi dengan UnitPrice nol:")
print(df.loc[zero_price, [
    "InvoiceNo", "StockCode", "Description",
    "Quantity", "UnitPrice"
]].head(10))

# Memeriksa Description kosong
print("\nContoh data tanpa Description:")
print(df.loc[missing_desc, [
    "InvoiceNo", "StockCode", "Description",
    "Quantity", "UnitPrice"
]].head(10))

print("\nJumlah StockCode pada data tanpa Description:")
print(df.loc[missing_desc, "StockCode"].nunique())

print("\nJumlah baris tanpa Description tetapi memiliki StockCode:")
print(
    (missing_desc & df["StockCode"].notna()).sum()
)

print("\nPemeriksaan detail selesai.")
