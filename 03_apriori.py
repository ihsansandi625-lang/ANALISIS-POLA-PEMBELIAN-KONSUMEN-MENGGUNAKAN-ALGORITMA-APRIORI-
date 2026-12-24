
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

# ==========================================
# 1. MEMBACA TRANSACTION BASKET
# ==========================================
file_path = "dataset/Transaction_Basket.csv"

basket = pd.read_csv(
    file_path,
    index_col="InvoiceNo",
    dtype={"InvoiceNo": str},
    low_memory=False
)

# Memastikan seluruh kolom produk bertipe integer
basket = basket.astype(bool)

print("=" * 60)
print("PENERAPAN ALGORITMA APRIORI")
print("=" * 60)

print(f"\nJumlah transaksi: {basket.shape[0]:,}")
print(f"Jumlah produk: {basket.shape[1]:,}")

# ==========================================
# 2. MENENTUKAN PARAMETER APRIORI
# ==========================================
min_support = 0.01
min_confidence = 0.50
min_lift = 1.00

print("\nParameter eksperimen:")
print(f"Minimum Support    : {min_support}")
print(f"Minimum Confidence : {min_confidence}")
print(f"Minimum Lift       : {min_lift}")

# ==========================================
# 3. MENEMUKAN FREQUENT ITEMSETS
# ==========================================
print("\nMenjalankan algoritma Apriori...")

frequent_itemsets = apriori(
    basket,
    min_support=min_support,
    use_colnames=True,
    low_memory=True
)

print("\nJumlah frequent itemsets:")
print(len(frequent_itemsets))

# ==========================================
# 4. MENGURUTKAN FREQUENT ITEMSETS
# ==========================================
frequent_itemsets = frequent_itemsets.sort_values(
    by="support",
    ascending=False
)

print("\n10 Frequent Itemsets teratas:")
print(frequent_itemsets.head(10))

# ==========================================
# 5. MEMBENTUK ASSOCIATION RULES
# ==========================================
print("\nMembentuk Association Rules...")

if len(frequent_itemsets) > 0:
    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=min_confidence
    )

    # Memfilter aturan berdasarkan lift
    rules = rules[rules["lift"] >= min_lift]

    rules = rules.sort_values(
        by=["lift", "confidence", "support"],
        ascending=False
    )

    print("\nJumlah Association Rules:")
    print(len(rules))

    print("\n10 Association Rules teratas:")

    if len(rules) > 0:
        print(
            rules[
                [
                    "antecedents",
                    "consequents",
                    "support",
                    "confidence",
                    "lift"
                ]
            ].head(10).to_string(index=False)
        )
    else:
        print("Tidak ditemukan aturan yang memenuhi parameter.")

else:
    rules = pd.DataFrame()
    print("Tidak ditemukan frequent itemsets.")

# ==========================================
# 6. MENYIMPAN HASIL
# ==========================================
frequent_itemsets.to_csv(
    "dataset/Frequent_Itemsets.csv",
    index=False
)

rules.to_csv(
    "dataset/Association_Rules.csv",
    index=False
)

print("\n" + "=" * 60)
print("PROSES APRIORI SELESAI")
print("=" * 60)

print("Frequent itemsets disimpan:")
print("dataset/Frequent_Itemsets.csv")

print("\nAssociation rules disimpan:")
print("dataset/Association_Rules.csv")
