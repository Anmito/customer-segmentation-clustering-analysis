# Customer Segmentation with Clustering and PCA
This assignment is based on a previous course assignment, but it has been refined. 
Artificial intelligence has been used to correct coding errors and to assist in writing analyses.

Between the analyses, I explain important key terms, which are marked as:

*key term*=in the analysis

## What was the most difficult part in this exercise? 
The most difficult part to me of the exercise was understanding how the different stages of the analysis were connected. It was not enough to run the clustering algorithms; the data first had to be cleaned and standardized correctly, after which the predictions, silhouette scores, and cluster centroids had to be stored for each tested number of clusters.

Another challenging part was distinguishing between clustering and PCA. The clustering was performed using the three standardized features: age, income, and spending score. PCA did not create the clusters but projected the three-dimensional data into two dimensions so that the results could be visualized. The cluster centroids also had to be transformed into the same PCA space before they could be displayed correctly.

Interpreting the final results was more difficult than producing the plots. The cluster numbers themselves have no meaning, so each group had to be examined using its age, income, and spending-score distributions. The boxplots helped reveal the characteristics of the clusters, but they also required an understanding of medians, quartiles, variation, and outliers :)

### 1. Purpose of the analysis

This project explores a customer dataset containing 200 observations. The main goals are to inspect and preprocess the data, compare scaling methods, study the effect of an outlier, identify customer segments with agglomerative hierarchical clustering, evaluate alternative clusterings with the silhouette coefficient, and visualize the results with Principal Component Analysis (PCA).

The analysis uses the following customer attributes:

* gender: a categorical customer attribute.
* age: the customer's age;
* income: the customer's annual income;
* spending_score: a score describing the customer's spending behaviour;

For exmple we have (customer ID is first): 0001,Male,19,15,39


The customer ID is not used as an input feature because it identifies a row but does not describe customer behaviour.

### Requirements
import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

import seaborn as sns

from matplotlib.patches import Ellipse

from sklearn.preprocessing import minmax_scale, scale

from sklearn.cluster import AgglomerativeClustering

from sklearn.metrics import silhouette_score

from sklearn.decomposition import PCA

### 2.  Initial data inspection & data cleaning

The structure and descriptive statistics of the dataset can be inspected with:

data.info()

data.describe(include="all")

The argument include="all" asks Pandas to summarize both numeric and categorical columns. Numeric columns receive statistics such as the mean, standard deviation, minimum, quartiles, and maximum. Categorical columns receive information such as the number of unique values, most common value, and its frequency.

### Cleaning the gender variable (Task 4.)

The data contained the values Female, Male, and M. I decided to remove the category "M". After cleaning, the dataset contains 112 female and 85 male customers. (=197 persons). I found myself thinking that “M” and “Male” probably should have been combined instead of deleted, but it was already too late :p.

![Gender variable before](docs/images/image-1.png) ![Gender variable after cleaning](docs/images/image-2.png)

### 3. Analysis of the original distributions

#### 3.1 Histograms of age, income, and spending score (Task 3.)

The histograms show how observations are distributed before any scaling or clustering.

These features use different scales. That distinction becomes important when distances between customers are calculated later.
The histograms show how observations are distributed before any scaling or clustering.

The age distribution covers the complete adult range from 18 to 70. The observations are not concentrated in a single narrow age group, although younger and middle-aged customers occur frequently. This variation suggests that age may help separate different customer types.

The income distribution extends from low to relatively high income values. Many customers are located in the middle of the observed range, while fewer customers occupy the highest-income region. The distribution is therefore not perfectly symmetric. High-income observations lengthen the upper part of the distribution.

The spending-score distribution covers nearly the full 1–99 range. Customers therefore include both very low and very high spenders. This feature is likely to be particularly useful for segmentation because customers with similar incomes may nevertheless behave very differently in their spending.

The histograms display frequencies, so taller bars indicate more customers within an interval. They complement the later boxplots, which emphasize medians, quartiles, spread, and outliers instead of exact frequencies.

![Histogram of numeric features](docs/images/image.png)

#### 3.2 Gender proportions (Task 4.)

The gender bar plot presents relative frequencies rather than raw counts. The female category represents 112 of 197 customers, or 56%, while the male category represents 85 customers, or 44%.

Because the y-axis is limited to 0–1, a bar height of 0.56 means 56% rather than 56 customers. This common scale makes proportions easy to compare.

The graph should be interpreted as a description of this sample only. It does not establish that the same proportions apply to the complete customer population.

![Gender variable after cleaning](docs/images/image-2.png)


### 4. Feature generation and exploration (Task 5.)

Feature generation creates new variables from existing ones. In this exercise, the continuous age and income attributes were converted into categories. The objective was not to improve the later distance-based clustering, but to make customer composition easier to summarize and visualize.

The generated age categories were:
under 23, 23–29, 30–39, 40–49, and 50+

The generated income categories were:
0–30k, 31–60k, 61–90k, 91–120k, and 121–150 k

Categorization improves interpretability because statements such as “most customers aged 30–39 are in the 61–90k income category” are easier to understand than a long list of individual values. The trade-off is information loss: customers aged 30 and 39 receive the same age-category label even though their exact ages differ. Category boundaries are also analyst-defined, so a customer close to a boundary can be placed in a different group because of a very small numerical difference.

For these reasons, the categories are useful for exploration and reporting, while the original standardized numeric variables remain more appropriate for clustering.

#### 4.1 Distribution of customer by age category

The largest group is 30–39, containing 61 customers, or almost one-third of the complete sample. Customers aged 50 or above form the second-largest group with 45 observations. The smallest group is customers under 23, with 25 observations.

The sample therefore emphasizes customers aged 30 and above: 145 of the 200 customers, or 72.5%, fall into the 30–39, 40–49, or 50+ groups. This matters when interpreting later summaries because patterns among older age groups are based on more observations than patterns among the youngest customers.

The bar chart shows group sizes, not the spread of exact ages within each group. It also does not show whether customers at a particular age are concentrated near the lower or upper boundary of a category.

![ Distribution of customers by age category](docs/images/image-3.png)

#### 4.2 Joint distribution of age and income categories 

The grouped bar chart compares income-category counts within each age category. Its main patterns are:

* The 30–39 age group is both the largest age category and the most diverse in income. It contains customers from every income category. Its largest subgroup is 61–90k, with approximately 28 customers.
* Customers aged 50+ are concentrated particularly strongly in the 31–60k category, which contains approximately 22 customers. The 61–90k category is the next largest for this age group, with approximately 15.
* The 40–49 group is split mainly between 31–60k and 61–90k, with approximately 16 and 15 customers respectively.
* Customers aged 23–29 occur mostly in the three lower and middle income categories. Only a small number appear in 91–120k, and none appear in 121–150k.
* Customers under 23 occur only in the 0–30k, 31–60k, and 61–90k categories. No customers in this youngest group belong to the two highest income categories.
* The highest 121–150k category is rare. It contains only about four customers in total: approximately three aged 30–39 and one aged 40–49.
* The 91–120k category is also concentrated among customers aged 30–39, who account for about 10 of its observations.

![Joint distribution of age and income categories](docs/images/image-4.png)

### 5. Scaling the numeric attributes (Task 6.)

Distance-based methods are sensitive to measurement scales. If raw values were used, income could influence customer distances more strongly than age simply because its numerical range is larger. Scaling places the features on comparable numerical scales.

#### 5.1 Min-max scaling 

Min–max scaling maps each feature to the interval [0, 1]:

$$
x_{scaled}=\frac{x-x_{min}}{x_{max}-x_{min}}.
$$

The smallest observed value becomes 0 and the largest becomes 1. Intermediate observations retain their relative positions between the minimum and maximum.

This transformation is useful when a fixed range is required. However, it depends directly on the two extreme values and is therefore sensitive to outliers.

![Min-Max scaling](docs/images/image-5.png)

#### 5.2 Standardization 

Standardization transforms an observation into a z-score:

$$
z=\frac{x-\mu}{\sigma}.
$$

After standardization, each feature has a mean of approximately 0 and a population standard deviation of approximately 1. A value of +1 is one standard deviation above the feature mean, while -1 is one standard deviation below it.

Standardization does not restrict values to a fixed interval. Large positive or negative values are possible. It is appropriate here because clustering uses distances and all three attributes should contribute on comparable scales.

Tiny calculated means such as -1.02e-16 are effectively zero and result from floating-point precision. A Pandas standard deviation of approximately 1.0025 instead of exactly 1 results from Pandas using the sample standard deviation by default. Using ddof=0 confirms the population standard deviation of 1 used by scikit-learn.

![Standardization](docs/images/image-6.png)

### 6. Analysis of the data boxplots (Task 6.)

First, let's tell what is boxplot:
A boxplot summarizes the complete dataset rather than selecting only 50% of it. The coloured box highlights the middle 50% of observations:

* The bottom of the box is the first quartile, Q1;
* The line inside the box is the median of the complete sample;
* The top of the box is the third quartile, Q3;
* The box height is the interquartile range, IQR = Q3 - Q1;
* The whiskers show ordinary observations outside the box;
* Separate points indicate potential outliers.

-> A taller box means that this middle half is distributed across a wider range. A smaller box means that the middle half is concentrated within a narrower range.

#### 6.1 Min-max scaled boxplots

In the min–max plot, every feature lies between 0 and 1. The median is not expected to equal 0.5. For example, an income median around 0.38–0.44 means that the median is located 38–44% of the way from the observed minimum to the observed maximum. It does not mean that the average income is 38–44%, nor does it by itself classify customers as low-income.

The income plot contains a high potential outlier. Because min–max scaling uses the maximum, this observation influences the location of all other scaled income values.

The spending-score box is relatively large, indicating that the middle 50% of spending scores covers a broad portion of the observed spending range. Age and income have somewhat more concentrated middle regions relative to their complete ranges.

#### 6.2 Standardized boxplots

The standardized plot expresses values in standard-deviation units. Values occur on both sides of zero. Standardization makes the mean zero, whereas the line shown in a boxplot is the median. The median therefore does not have to be exactly zero.

The same high-income observation remains visible as a potential outlier, now at approximately 2.9 standard deviations above the mean. Scaling changes the numerical axis but does not remove unusual observations or change the ordering of the data.

![Scaled data boxplots](docs/images/image-7.png)

### 7. Effect of an artifical outlier (Task 6.)

The exercise creates a separate copy of the age data and replaces the final original age of 30 with an artificial value of 150. The original dataset still has a maximum age of 70. The value 150 exists only in age_w_outlier and is intentionally unrealistic so that its effect is easy to see.

#### 7.1 Min-Max scaling with and without the outlier 

Without the outlier, the age range is 18–70. The minimum becomes 0, the maximum becomes 1, and the ordinary observations use the complete interval.

With the artificial age of 150, that observation becomes the new maximum and therefore receives the scaled value 1. The former maximum age of 70 becomes:

$$
\frac{70-18}{150-18}\approx0.39.
$$

Consequently, every genuine age is compressed into approximately the bottom 39% of the scale. The box becomes lower and smaller, while the artificial observation appears separately at 1.

This is a strong visual demonstration of min–max scaling's sensitivity to outliers. One extreme observation determines an endpoint of the entire scale.

![Min-Max scaling with & without the outlier](docs/images/image-8.png)

### 7.2 Standardization with and without the outlier

The standardized boxplots look more similar because standardization recalculates the mean and standard deviation from all 200 observations. One outlier influences both quantities, but it remains only one observation out of 200.

The ordinary ages become slightly more compressed because the outlier increases the standard deviation. The outlier itself appears near a z-score of 7, meaning that it is approximately seven standard deviations above the new mean.

The boxplot's central line remains slightly below zero because it represents the median, while standardization centres the mean. The very large value pulls the mean upward more strongly than it affects the median.


![Standardization with & without the outlier](docs/images/image-9.png)

### 8. Agglomerative hierarchical clustering (Task 7.)

*Cluster* = A group of customers considered similar under the chosen features and distance rule


#### First, let's find out, how agglomerative clustering works:

*Agglomerative clustering* = A bottom-up process that starts with individual observations and repeatedly merges clusters
Each customer is represented by three standardized coordinates:
(age, income, spending score)

For example:

* Customer A = (25 years old, 30k income, spending score 80)
* Customer B = (27 years old, 32k income, spending score 75)
* Customer C = (60 years old, 90k income, spending score 20)

Customers A and B are similar on all three attributes -> the algorithm may place them in the same group. Customer C is clearly different and may be assigned to another group.

Spending score is deliberately included as an input. This is unsupervised learning: there is no known target class that the model is trying to predict. Instead, the algorithm searches for structure using all three customer attributes.

#### 8.1 The bottom-up merging process

Agglomerative hierarchical clustering starts with every customer as a separate cluster. With 200 customers, there are initially 200 clusters.

The algorithm then:

1. finds the two clusters considered closest under the selected linkage rule;
2. merges them into a new cluster;
3. recalculates the relationships between the new cluster and the remaining clusters;
4. finds and merges the next closest pair;
5. repeats this process until the requested number of clusters remains.

If four clusters are requested, the algorithm stops merging when four customer groups remain. The method is hierarchical because every larger group is built from groups created earlier in the process.

The concept of “closest clusters” is straightforward when each cluster contains one customer. Once a cluster contains several customers, however, there is no single self-evident distance between two complete groups. The linkage criterion defines how this group-to-group relationship is measured.

#### 8.2 Linkage criterion

*Linkage criterion* = The rule defining which two complete clusters are considered closest

*Single linkage* = Single linkage uses the distance between the nearest pair of observations, one from each cluster.  
A  A  A  <--- shortest pairwise distance --->  B  B  B.

If only one point in cluster A is close to one point in cluster B, the two groups may be merged. This can create a chaining effect, in which observations form a long connected sequence even when the two ends of the sequence are very different. (This behaviour explains why single linkage performed poorly in this dataset.)

*Complete linkage* = Complete linkage uses the distance between the farthest pair of observations in the two clusters. It asks whether even the most distant members of the proposed merged group remain reasonably close.

This criterion discourages long chains and tends to create compact groups. A merge that would produce a cluster with widely separated members is less likely to occur.

*Average linkage* = Average linkage calculates the average distance across all pairs containing one customer from each cluster. It considers the overall relationship between the groups instead of using only the closest or farthest pair.

It can be understood as a compromise between single and complete linkage. In this dataset, average linkage performed particularly well for five clusters and was the best criterion for several other cluster counts.

*Ward linkage* = Ward linkage selects the merge that causes the smallest increase in within-cluster variance.  In practical terms, it asks:

Which two clusters can be combined while keeping the resulting groups as internally homogeneous as possible?

Ward linkage often creates compact, approximately spherical, and relatively balanced groups. These are tendencies rather than guarantees. Ward uses Euclidean distance

#### Best linkage method in this task was ward. Ward produced the best overall solution in this analysis: six clusters with a silhouette score of approximately 0.420.

All combinations of 2–10 clusters and the four linkage criteria were evaluated, producing 36 models. The best linkage for each cluster count was:

![Best linkage per cluster](docs/images/image-11.png)

#### 8.3 What the silhouette score coefficient means? 

*Silhouette coefficient* = Measures within-cluster cohesion and separation from neighbouring clusters

The silhouette coefficient evaluates two questions for each customer:

* How close is the customer to other customers in the same cluster?

* How far is the customer from the nearest alternative cluster?

Let a(i) be a customer's average distance to its own cluster and b(i) its smallest average distance to another cluster. The individual silhouette value is:

$$
s(i)=\frac{b(i)-a(i)}{\max(a(i),b(i))}.
$$

The reported clustering score is the average across all customers.

Interpretation:

Close to 1: customers are close to their own group and far from neighbouring groups. The clusters are compact and clearly separated.

Close to 0: many customers lie near cluster boundaries. The groups overlap or their boundaries are unclear.

Below 0: some customers are, on average, closer to another cluster than to the one to which they were assigned.

A larger score is generally preferable. However, the largest score is not automatically the only correct clustering. Silhouette measures geometric cohesion and separation, not whether the groups are useful for a particular business decision.

### 9. PCA projection and visual cluster analysis (Task 8.)

*PCA* = PCA transforms the three standardized features into new components. The first component captures the largest possible amount of variation, and the second captures the largest remaining amount while being perpendicular to the first.

The PCA axes are not simply age or income. Each is a weighted combination of age, income, and spending score. PCA does not perform clustering; it only provides a two-dimensional view of the three-dimensional customer data.

Because one dimension is omitted, customers that are separated in the original clustering space can appear close or overlapping in the projection. The plot is therefore a valuable interpretation aid but not a complete representation of the clustering.


#### 9.1  Six-cluster Ward projection & Ellipses
*Eigenvalue* = The amount of variance along a principal direction; determines ellipse size

*Eigenvector* = The direction associated with an eigenvalue; determines ellipse orientation


The ellipses summarize each cluster's approximate centre, direction, and spread in the two-dimensional projection.
The centre of an ellipse is the mean PC1 and PC2 position of the cluster. The covariance matrix describes how the points vary together. Its eigenvalues represent variance along the cluster's two main directions:

* a large eigenvalue corresponds to a direction with substantial spread;
* a small eigenvalue corresponds to a direction with limited spread;
* similar eigenvalues produce a more circular ellipse;
* very different eigenvalues produce a long, narrow ellipse.

The associated eigenvectors define the directions themselves and therefore determine the ellipse's angle. The ellipses use approximately two standard deviations in each principal direction.

The shapes are visual summaries rather than exact cluster boundaries. Some valid cluster members can lie outside an ellipse. Overlapping ellipses indicate that the projected clusters share space, but some of that overlap may be caused by reducing three dimensions to two.

The lower-left ellipse is small and isolated, indicating a compact, clearly separated group. Several central ellipses overlap, reinforcing the conclusion that the central customer groups are harder to distinguish. The elongated lower-right ellipse indicates greater variation along PC1 than PC2 within that group.

![PCA projection with cluster ellipses ](docs/images/image-10.png)

### 10. Five clusters: effect of the linkage criterion (Task 8.)

##### Average linkage
Average linkage gives the best five-cluster result. The plot contains several recognisable regions and avoids the extreme imbalance seen under single linkage. Some central overlap remains, which explains why the score is moderate rather than close to 1.

##### Complete linkage
Complete linkage is nearly as strong. By considering the most distant members of the groups, it discourages elongated chains and produces relatively compact clusters. Its score of approximately 0.400 is only slightly below average linkage.

##### Ward linkage
Ward also provides a plausible five-group interpretation, but its score is lower at approximately 0.390. The central area contains more ambiguity, and some groups that appear separable under the six-cluster solution are merged when only five clusters are permitted.

##### Single linkage
Single linkage behaves very differently. Almost all observations belong to one large cluster, while a few individual or very small groups receive separate labels. Its silhouette score of approximately 0.003 is essentially zero, indicating almost no useful separation.

The result illustrates the chaining effect: a series of locally close customers can connect broad areas of the dataset even when the resulting large cluster is not globally compact.


![Five clusters](docs/images/image-12.png)

#### 10.1 Ward linkage, effect of the number of clusters

##### Six clusters
Six clusters provide the strongest balance between internal compactness and separation. The main outer structures are represented as separate groups without fragmenting the projection excessively. This is both the numerical winner and a visually defensible solution.

##### Seven clusters
Seven clusters divide some of the existing structures further. The extra division does not produce clearer global separation, and the silhouette score decreases to approximately 0.398. This suggests that at least one of the new divisions separates customers that are still relatively similar.

##### Five clusters
Five clusters require some structures to be merged. The plot remains interpretable, but some customer types that appear distinct in the six-cluster view are combined. The lower score suggests that this merging reduces cluster cohesion or separation. 

##### Ten clusters
Ten clusters create a more fragmented solution with several small groups. More clusters always permit a finer division, but finer does not automatically mean better. Here, the extra subdivisions do not correspond to equally clear natural structures, and the score remains below the six-cluster result.

![Four best clusters using ward](docs/images/image-13.png)

#### 10.2 Do the visual interpretation and silhouette score coefficient agree? 

They broadly agree. Six clusters with Ward linkage have the highest silhouette coefficient and also provide a reasonable visual balance in the PCA projection. Several clusters are compact and visibly separated, while the number of groups is not so large that the result becomes excessively fragmented.

The agreement is not absolute. PCA displays only two components, whereas clustering uses three standardized features. Some genuine separation can be hidden in the omitted dimension. In addition, silhouette evaluates geometry, while a useful customer segmentation also requires understandable and actionable customer profiles.

### 11. K-means clustering (Task 9.)

*K-Means* = K-Means is an unsupervised learning algorithm that divides observations into a predefined number of groups, denoted by k. In this analysis, every customer is represented by three standardized attributes: age, income, and spending score. The algorithm begins by selecting k initial cluster centres, called centroids. Each customer is assigned to the nearest centroid using Euclidean distance.

K-means works as follows:

1. Select k cluster centers.
2. Each customer is assigned to the cluster with the nearest cluster center.
3. The new cluster center for each cluster is calculated as the average of its customers.
4. Customers are reassigned to the cluster with the nearest new cluster center.
5. The process continues until the clusters no longer change significantly.

The four plots show the K-Means solutions with the highest silhouette coefficients. The six-cluster solution achieved the highest score, approximately 0.428, followed closely by the nine-, seven-, and five-cluster solutions. The red X markers show the cluster centroids after they have been transformed into the same two-dimensional PCA space as the customer observations. Each centroid represents the average standardized position of its cluster in terms of age, income, and spending score. The plots contain exactly one data centroid for each cluster. As the number of clusters increases, the customer groups are divided into smaller and more detailed segments. However, the silhouette results indicate that six clusters provide the best tested balance between cluster compactness and separation.

![K-means clustering](docs/images/image-14.png)
'
### 12. Interpretation of the customer clusters (Task 10.)

* Age chart: age in years, approximately 18–70
* Income chart: annual income in thousands, approximately 15–137 k
* Spending chart: spending score, scale 1–100

#### Results

* Cluster 0 contains mainly older customers, with a median age of approximately 54. Their income and spending scores are both moderate. This cluster can be described as older, middle-income customers with average spending behaviour.
* Cluster 1 contains considerably younger customers, with a median age of approximately 26. Their income and spending scores are also moderate. Clusters 0 and 1 therefore have relatively similar income and spending behaviour but represent different demographic groups because of the clear difference in age.
* Cluster 2 contains mostly middle-aged customers with high incomes but low spending scores. Their median income is approximately 86, while their median spending score is only about 16. This group can be interpreted as high-income but cautious or low-spending customers.
* Cluster 3 contains younger adults with high incomes and high spending scores. Their median income is approximately 79 and their median spending score is above 80. This group represents high-income, high-spending customers and may be an especially valuable customer segment.
* Cluster 4 consists mainly of very young customers with low incomes but high spending scores. Their median age is approximately 23, median income approximately 24, and median spending score approximately 77. Despite having low incomes, these customers display strong spending behaviour.
* Cluster 5 contains mainly middle-aged and older customers with low incomes and low spending scores. The age distribution is relatively broad, but the median age is approximately 46. This group can be described as low-income, low-spending customers.


The clusters therefore reveal several meaningful contrasts. Clusters 2 and 3 have similarly high incomes, but their spending behaviour is almost opposite. Likewise, clusters 4 and 5 both have low incomes, but Cluster 4 contains young high spenders, whereas Cluster 5 contains older low spenders. Clusters 0 and 1 have moderate income and spending levels but differ clearly in age. This demonstrates why examining all three features together is more informative than studying each feature separately.

![Spending Score by Cluster]((docs/images/image-15.png)

![Age by clusters](docs/images/image-16.png)

![Income by clustera](docs/images/image-17.png)

### 13.  Exercise limitations

1. The dataset is small. Two hundred customers may not represent the broader customer population.

2. The features are limited. Other variables could change the segmentation substantially.

3. PCA loses information. The two-dimensional projection does not preserve the complete three-dimensional geometry.

4. Silhouette is not a business metric. A geometrically strong cluster may not be actionable or meaningful in practice.

5. Hierarchical clustering is deterministic for the chosen inputs and settings, but sensitive to preprocessing. Different scaling, features, or outlier treatment can produce different groups.
6. K-means makes assumptions about cluster structure. It generally works best when clusters are relatively compact and roughly spherical. It may perform less effectively when clusters have irregular shapes or substantially different sizes.
7. K-means can be affected by its initial centroid locations. In this analysis, n_init=10 was used to reduce this sensitivity, while random_state=42 made the results reproducible.
8. Cluster labels are arbitrary. Labels such as 0, 1, 2, 3, 4, and 5 are only identifiers. They do not indicate an order, ranking, size, or quality difference between the customer groups.
9. The silhouette scores are moderate rather than extremely high. The best score was approximately 0.428, which indicates meaningful structure but also some overlap between the customer groups.




## Conclusion 

The analysis demonstrates that preprocessing, clustering method, linkage criterion, and the selected number of clusters all affect the resulting customer segmentation. Standardization was important because both agglomerative clustering and K-means rely on distances between age, income, and spending score. Without standardization, a feature with a larger numerical scale could have had an excessive influence on the results.

Among the agglomerative clustering alternatives, Ward linkage with six clusters produced the highest silhouette coefficient, approximately 0.420. Single linkage performed poorly because its chaining behaviour placed most observations into one dominant cluster. Average and complete linkage produced more balanced results, but neither exceeded the best Ward result.

K-means with six clusters achieved the highest overall silhouette coefficient, approximately 0.428, and was therefore selected as the final clustering solution. Although the improvement over Ward clustering was relatively small, K-means provided the strongest statistical separation among the tested alternatives.

The six K-means clusters represent distinct combinations of age, income, and spending behaviour. The results identify, for example, high-income customers with either high or low spending scores, low-income customers with different spending behaviours, and middle-income customers belonging to different age groups. This demonstrates that customers with similar income levels do not necessarily behave in the same way.

The cluster boxplots support this interpretation by showing differences in the age, income, and spending-score distributions of the six groups. The automatically generated clusters broadly reflect the patterns found during manual feature exploration, but they provide a more detailed segmentation because they use the exact continuous values of all three numerical features simultaneously instead of predefined age and income categories.

