"""
Program 15
Question: Getting started with a visualization tool using data file formats,
connecting your data to the tool, and creating basic charts (line, bar chart, treemap).
"""

import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px

data = {
    "Month": ["Jan", "Feb", "Mar", "Apr", "May", "Jun"],
    "Region": ["North", "South", "East", "West", "North", "South"],
    "Category": ["Furniture", "Office Supplies", "Electronics", "Furniture", "Electronics", "Furniture"],
    "Sales": [12000, 8000, 15000, 13000, 17000, 9000]
}

df = pd.DataFrame(data)

# Line chart
plt.figure(figsize=(8, 5))
plt.plot(df["Month"], df["Sales"], marker='o')
plt.title("Sales Over Time (Line Chart)")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.grid(True)
plt.show()

# Bar chart
plt.figure(figsize=(8, 5))
plt.bar(df["Region"], df["Sales"])
plt.title("Sales by Region (Bar Chart)")
plt.xlabel("Region")
plt.ylabel("Sales")
plt.show()

# Tree map
fig = px.treemap(
    df,
    path=["Category", "Region"],
    values="Sales",
    color="Sales",
    title="Sales Distribution by Category and Region (Tree Map)"
)
fig.show()
