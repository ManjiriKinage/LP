import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("office-supply-sales.csv")
df["TotalSales"] = df["Units"] * df["Unit Price"]

# i. Bar Chart
df.groupby("Item")["Units"].sum().plot(kind="bar")
plt.title("Units Sold per Item")
plt.xlabel("Item")
plt.ylabel("Units")
plt.show()

# ii. Line Chart
df.groupby("Region")["Units"].sum().plot(kind="line", marker="o")
plt.title("Units Sold by Region")
plt.xlabel("Region")
plt.ylabel("Units")
plt.show()

# iii. Pie Chart
df.groupby("Item")["Units"].sum().plot(kind="pie", autopct="%1.1f%%")
plt.title("Item-wise Sales Share")
plt.ylabel("")
plt.show()

# iv. Stacked Bar Chart
df.groupby("Item")[["Units","TotalSales"]].sum().plot(kind="bar", stacked=True)
plt.title("Stacked Bar Chart")
plt.xlabel("Item")
plt.ylabel("Value")
plt.show()

# v. Clustered Column Chart
df.groupby("Item")[["Units","TotalSales"]].sum().plot(kind="bar")
plt.title("Clustered Column Chart")
plt.xlabel("Item")
plt.ylabel("Value")
plt.show()

# vi. Area Chart
df.groupby(["Region","Item"])["Units"].sum().unstack().plot(kind="area")
plt.title("Area Chart")
plt.xlabel("Region")
plt.ylabel("Units")
plt.show()

# vii. Combo Chart
data = df.groupby("Region").agg({"Units":"sum","Unit Price":"mean"})

fig, ax1 = plt.subplots()
ax1.bar(data.index, data["Units"])
ax1.set_ylabel("Units")

ax2 = ax1.twinx()
ax2.plot(data.index, data["Unit Price"], marker="o")
ax2.set_ylabel("Unit Price")

plt.title("Combo Chart")
plt.show()
