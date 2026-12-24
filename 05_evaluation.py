
import pandas as pd
import ast
import matplotlib.pyplot as plt

# ==========================================
# 1. MEMBACA HASIL APRIORI DAN PRODUCT MAP
# ==========================================
rules = pd.read_csv("dataset/Association_Rules.csv")
product_map = pd.read_csv("dataset/Product_Description_Map.csv")

print("=" * 65)
print("EVALUASI ASSOCIATION RULES")
print("=" * 65)

print(f"\nJumlah association rules: {len(rules):,}")

# ==========================================
# 2. MEMBUAT PEMETAAN KODE PRODUK
# ==========================================
product_dictionary = dict(
    zip(
        product_map["StockCode"].astype(str),
        product_map["Description"]
    )
)

# ==========================================
# 3. MENGUBAH STRING FROZENSET MENJADI SET
# ==========================================
def parse_itemset(value):
    value = str(value).strip()

    # Menghilangkan pembungkus frozenset(...)
    if value.startswith("frozenset(") and value.endswith(")"):
        value = value[len("frozenset("):-1]

    return ast.literal_eval(value)


rules["antecedents_set"] = rules["antecedents"].apply(
    parse_itemset
)

rules["consequents_set"] = rules["consequents"].apply(
    parse_itemset
)

# ==========================================
# 4. MENERJEMAHKAN KODE MENJADI NAMA PRODUK
# ==========================================
def translate_products(itemset):
    descriptions = []

    for code in itemset:
        code = str(code)
        description = product_dictionary.get(
            code,
            f"Unknown Product ({code})"
        )
        descriptions.append(description)

    return ", ".join(sorted(descriptions))


rules["antecedents_name"] = rules["antecedents_set"].apply(
    translate_products
)

rules["consequents_name"] = rules["consequents_set"].apply(
    translate_products
)

# ==========================================
# 5. EVALUASI BERDASARKAN SUPPORT
# ==========================================
top_support = rules.sort_values(
    by="support",
    ascending=False
).head(10)

print("\n" + "=" * 65)
print("10 ASSOCIATION RULES DENGAN SUPPORT TERTINGGI")
print("=" * 65)

print(
    top_support[
        [
            "antecedents_name",
            "consequents_name",
            "support",
            "confidence",
            "lift"
        ]
    ].to_string(index=False)
)

# ==========================================
# 6. EVALUASI BERDASARKAN CONFIDENCE
# ==========================================
top_confidence = rules.sort_values(
    by="confidence",
    ascending=False
).head(10)

print("\n" + "=" * 65)
print("10 ASSOCIATION RULES DENGAN CONFIDENCE TERTINGGI")
print("=" * 65)

print(
    top_confidence[
        [
            "antecedents_name",
            "consequents_name",
            "support",
            "confidence",
            "lift"
        ]
    ].to_string(index=False)
)

# ==========================================
# 7. EVALUASI BERDASARKAN LIFT
# ==========================================
top_lift = rules.sort_values(
    by="lift",
    ascending=False
).head(10)

print("\n" + "=" * 65)
print("10 ASSOCIATION RULES DENGAN LIFT TERTINGGI")
print("=" * 65)

print(
    top_lift[
        [
            "antecedents_name",
            "consequents_name",
            "support",
            "confidence",
            "lift"
        ]
    ].to_string(index=False)
)

# ==========================================
# 8. STATISTIK DESKRIPTIF
# ==========================================
print("\n" + "=" * 65)
print("STATISTIK DESKRIPTIF ASSOCIATION RULES")
print("=" * 65)

statistics = rules[
    ["support", "confidence", "lift"]
].describe()

print(statistics)

# ==========================================
# 9. MENYIMPAN HASIL EVALUASI
# ==========================================
columns_to_save = [
    "antecedents_name",
    "consequents_name",
    "support",
    "confidence",
    "lift"
]

top_support[columns_to_save].to_csv(
    "dataset/Top_10_Support.csv",
    index=False
)

top_confidence[columns_to_save].to_csv(
    "dataset/Top_10_Confidence.csv",
    index=False
)

top_lift[columns_to_save].to_csv(
    "dataset/Top_10_Lift.csv",
    index=False
)

rules[columns_to_save].to_csv(
    "dataset/Evaluated_Association_Rules.csv",
    index=False
)

# ==========================================
# 10. VISUALISASI SUPPORT DAN CONFIDENCE
# ==========================================
plt.figure(figsize=(10, 6))

scatter = plt.scatter(
    rules["support"],
    rules["confidence"],
    c=rules["lift"],
    cmap="viridis",
    alpha=0.7
)

plt.colorbar(scatter, label="Lift")
plt.xlabel("Support")
plt.ylabel("Confidence")
plt.title("Relationship Between Support and Confidence")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(
    "dataset/Support_Confidence_Scatter.png",
    dpi=300
)
plt.close()

# ==========================================
# 11. VISUALISASI DISTRIBUSI LIFT
# ==========================================
plt.figure(figsize=(10, 6))

plt.hist(
    rules["lift"],
    bins=30,
    edgecolor="black"
)

plt.xlabel("Lift")
plt.ylabel("Frequency")
plt.title("Distribution of Association Rule Lift")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    "dataset/Lift_Distribution.png",
    dpi=300
)
plt.close()

print("\n" + "=" * 65)
print("EVALUASI SELESAI")
print("=" * 65)

print("File evaluasi berhasil disimpan.")
