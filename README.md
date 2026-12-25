# Path Analysis in Graphs for E-Commerce Purchase Path Optimization

**Live demo:** [labs.shayannoorullah.tech/paths](https://labs.shayannoorullah.tech/paths/)

Models shopper navigation on an online store as a weighted directed graph, where each page is a node and each move between pages is an edge weighted by how often shoppers take it. Graph algorithms then show how people actually reach checkout, which routes are most likely, and where they leave.

## What it does

- Builds the page graph from a clickstream CSV (`UserID, CurrentPage, NextPage, Timestamp`)
- Finds the route with the fewest steps (breadth-first search) and the most likely route (Dijkstra on transition probabilities)
- Measures conversion, average journey length and the pages where shoppers drop off
- Lists the most common full journeys and the busiest transitions

## Web version

The `web/` folder is a browser version of the analysis with an interactive graph. It runs entirely in the browser, loads the sample data from `navigation_data.csv`, and accepts your own CSV in the same format. Open `web/index.html` locally or use the live demo.

## Python version

The original analysis lives in `PATH ANALYSIS IN GRAPHS FOR E-COMMERCE PURCHASE PATH OPTIMIZATION/`:

```bash
pip install networkx matplotlib pandas
python main.py
```

The folder also holds the project report and a short demo video.
