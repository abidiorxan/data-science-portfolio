# 03 - Marketing Campaign Customer Segmentation (Clustering)

Group the customers in a marketing dataset into clear segments using unsupervised learning, then describe each group so it's actually useful (who they are, how much they spend, how they react to campaigns) instead of just a cluster number.

| | |
|---|---|
| Type | Clustering (unsupervised) |
| Goal | Find and describe customer groups |
| Features | Income, children at home, recency, total spend, total purchases, campaigns accepted, age, education, marital status |
| Dataset | Marketing campaign customer data ([Kaggle](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis)) |
| Notebook | `marketing_campaign_clustering.ipynb` |

## How I did it

1. Prep: filled missing income with the median, then scaled the features with StandardScaler so distance-based clustering isn't dominated by big columns like income.
2. Choosing how many clusters: I used two checks together.
   - the elbow method (WCSS), found automatically with the `kneed` library
   - the silhouette score across different cluster counts
   Both pointed to 3 clusters.
3. K-Means: fit with 3 clusters, then attached the labels back to the original data so I could read them.
4. K-Means + PCA: ran it again on PCA-reduced features to see if that made the groups cleaner.
5. Hierarchical clustering: tried Agglomerative clustering (Ward linkage) with a dendrogram as a second opinion on the K-Means groups.
6. Profiling: averaged income, spend, family size, and campaign response per group to turn each cluster into a customer type you can actually read.

## What the groups look like

The three groups mostly split by income and total spend, with family size and campaign response as smaller factors. It's the usual high-value / middle / budget split that a marketing team can target with different offers. The full per-group averages are in the notebook.

## What I practiced

Unsupervised learning, scaling for distance-based methods, picking the number of clusters properly (elbow + silhouette), K-Means, PCA for clustering, hierarchical clustering with dendrograms, and turning clusters into customer types a business can use.

## How to run

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis) and save it as `data/Clustering_marketing_campaign.xlsx`.
2. Run the notebook from start to finish.

The dataset is not included in the repo.
