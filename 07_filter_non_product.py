import pandas as pd

# ==========================================
# 1. MEMBACA DATA PEMETAAN PRODUK
# ==========================================
mapping = pd.read_csv("dataset/Product_Description_Map.csv")

print("=" * 65)
print("IDENTIFIKASI ITEM NON-PRODUK")
print("=" * 65)

# Kata kunci untuk menemukan item yang perlu diperiksa
keywords = [
    "POSTAGE",
    "CARRIAGE",
    "BANK CHARGES",
    "ADJUST",
    "MANUAL",
    "FEE",
    "DISCOUNT"
]

mapping["Description"] = mapping["Description"].fillna("").astype(str)

mask = mapping["Description"].str.upper().apply(
    lambda description: any(
        keyword in description for keyword in keywords
    )
)

candidates = mapping[mask].sort_values("Description")

print("\nItem yang perlu diperiksa:")
print(candidates.to_string(index=False))

print("\nJumlah item yang perlu diperiksa:", len(candidates))

# ==========================================
# 2. MEMERIKSA ATURAN ASOSIASI SUPPORT 1%
# ==========================================
rules = pd.read_csv("dataset/Association_Rules_S010.csv")

print("\n" + "=" * 65)
print("STRUKTUR DATA ASSOCIATION RULES")
print("=" * 65)

print("Jumlah aturan:", len(rules))
print("Kolom:", rules.columns.tolist())

print("\nContoh 5 aturan:")
print(rules.head().to_string(index=False))

print("\n" + "=" * 65)
print("PEMERIKSAAN SELESAI")
print("=" * 65)
