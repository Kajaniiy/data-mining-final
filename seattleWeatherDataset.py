import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

def main():

    # Step 1: Read Data

    dataRaw = [];
    weatherRaw = []
    DataFile = open("seattle-weather.csv")

    while True:
        theline = DataFile.readline()
        if len(theline) == 0:
            break

        readData = theline.strip().split(",")
        # Skip header if present
        if readData[0] == "date":
            continue

        # Convert only numeric columns
        try:
            row = [
                float(readData[1]),  # precipitation
                float(readData[2]),  # temp_max
                float(readData[3]),  # temp_min
                float(readData[4])   # wind
            ]
            dataRaw.append(row)
        except:
            # If conversion fails, treat as missing later
            dataRaw.append([np.nan, np.nan, np.nan, np.nan])
        
        weatherRaw.append(readData[5])

    
    DataFile.close()
    data = np.array(dataRaw)

    plt.figure(figsize=(6,4))
    plt.plot(data[:,1], data[:,2],".")
    plt.xlabel("Temperature (Min)")
    plt.ylabel("Temperature (Max)")
    plt.savefig("raw.png")

    #Step 2: Check missing values
    np.isnan(data).sum()
    np.isnan(data).sum(axis=0)
    #returns 0 for all columns, no missing values detcted

    # Step 3: Outlier Detection
    # Weather data will naturally have outliers in temperature due to extreme weather,
    # these values will naturally want to be kept
    # we can use IQR to cap these extreme values

    for col in range(data.shape[1]):

        # Skip precipitation
        # The upper bound of IQR for precipiation is too low when considering some of the
        # precip. values, instead we will do log transforming in consideration of any extreme outliers
        if col == 0:
            data[:, col] = np.log1p(data[:, col])
            continue

        column = data[:, col]

        Q1 = np.percentile(column, 25)
        Q3 = np.percentile(column, 75)
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers_before = np.sum((column < lower_bound) | (column > upper_bound))

        column[column < lower_bound] = lower_bound
        column[column > upper_bound] = upper_bound

        data[:, col] = column

        outliers_after = np.sum((column < lower_bound) | (column > upper_bound))

        print(f"Column {col}:")
        print(f"  Outliers before: {outliers_before}")
        print(f"  Outliers after: {outliers_after}")

        print(lower_bound, upper_bound)
    
    # Step 4: Feature Scaling using Standardisation
    # Since we have a fair amount of outliers we will use standardisation

    standardised_data = standard(data)

    plt.figure(figsize=(6,4))
    plt.plot(standardised_data[:,1], standardised_data[:,2],".")
    plt.xlabel("Temperature (Min)")
    plt.ylabel("Temperature (Max)")
    plt.savefig("after.png")

    # Step 5: Encoding weather feature (we can't directly use string labels)
    # I will be using one-hot encoding, since we only have 5 weather types (rain, fog , sun)

    categories = np.unique(weatherRaw)
    print("Categories:", categories)

    weather_encoded = np.zeros((len(weatherRaw), len(categories)))

    for i, val in enumerate(weatherRaw):
        idx = np.where(categories == val)[0][0]
        weather_encoded[i, idx] = 1

    print(weather_encoded)

    # Step 6: Combining scaled numeric data + weather data
    # this will allow us to have final dataset of numeric values only to cluster with

    #using horizontal stacking
    final_data = np.hstack((standardised_data, weather_encoded))

    #Step 7: Clustering with K-Means

    # Applying elbow method to determine suitable k value (turns out to be 3)
    inertia = []

    K_range = range(1, 11)

    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42)
        kmeans.fit(final_data)
        inertia.append(kmeans.inertia_)

    plt.plot(K_range, inertia, marker='o')
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia")
    plt.title("Elbow Method")
    plt.savefig("K-means_elbow.png")

    # Applying K-means on final dataset

    kmeans = KMeans(n_clusters=3, random_state=42)
    cluster_labels = kmeans.fit_predict(final_data)
    centroids = kmeans.cluster_centers_

    # Evaluate cluster accuracy with silhouette score
    score = silhouette_score(final_data, cluster_labels)
    print(f"Silhouette Score (K-Means): {score}")

    #Wind vs precipitation - shows stormy days

    reduced_data = final_data[:, [0,3]]
    centroids_reduced = centroids[:, [0,3]]

    plt.scatter(reduced_data[:, 0], reduced_data[:, 1], c=cluster_labels, cmap='viridis')
    plt.scatter(centroids_reduced[:, 0], centroids_reduced[:, 1], c='g', marker='X', s=200, label='Centroids')
    plt.xlabel('Precipitation (scaled)')
    plt.ylabel('Wind (scaled)')
    plt.title('K-Means Clustering: Precipitation vs Wind')
    plt.legend()
    plt.savefig("K-means_windxprecip.png")

    # Min vs Max temp - cold vs hot days

    reduced_data = final_data[:, [1,2]]
    centroids_reduced = centroids[:, [1,2]]

    plt.scatter(reduced_data[:, 0], reduced_data[:, 1], c=cluster_labels, cmap='viridis')
    plt.scatter(centroids_reduced[:, 0], centroids_reduced[:, 1], c='g', marker='X', s=200, label='Centroids')
    plt.xlabel('Max Temp (scaled)')
    plt.ylabel('Min Temp (scaled)')
    plt.title('K-Means Clustering: Max Temperature vs Min Temperature')
    plt.legend()
    plt.savefig("K-means_minxmax.png")

    # Precipitation vs Max temp - sunny vs cold days

    reduced_data = final_data[:, [0,1]]
    centroids_reduced = centroids[:, [0,1]]

    plt.scatter(reduced_data[:, 0], reduced_data[:, 1], c=cluster_labels, cmap='viridis')
    plt.scatter(centroids_reduced[:, 0], centroids_reduced[:, 1], c='g', marker='X', s=200, label='Centroids')
    plt.xlabel('Precipitation (scaled)')
    plt.ylabel('Max Temp (scaled)')
    plt.title('K-Means Clustering: Precipitation vs Max Temp')
    plt.legend()
    plt.savefig("K-means_precipxmax.png")

    # Applying PCA for more feature analysis
    # this allows us to graph the full dataset using x amount of PCs, I have chosen 2

    np.corrcoef(final_data, rowvar = False)
    pca = PCA(n_components=2)
    pca.fit(final_data)

    pca_data = pca.transform(final_data)

    plt.scatter(pca_data[:, 0], pca_data[:, 1], c=cluster_labels, cmap='viridis')
    centroids = kmeans.cluster_centers_
    centroids_pca = pca.transform(centroids)
    plt.scatter(centroids_pca[:, 0], centroids_pca[:, 1], c='red', marker='X', s=200, label='Centroids')
    plt.xlabel('Principal component 1')
    plt.ylabel('Principal component 2')
    plt.title('K-Means Clustering in PCA Space')
    plt.legend()
    plt.savefig("K-means_pca.png")

    # #silhouette score after pca
    score = silhouette_score(pca_data, cluster_labels) 
    print(f"Silhouette Score: {score}")

    # Step 8: Clustering with DBSCAN
    # DBSCAN allows us to include the natural outliers invovled with weather data, compared to K-Means which prefers
    # spherical sized clusters, DBSAN allows for arbitrary shapes that will fit the outliers into a cluster
    # DBSCAN also does not require a predefined value like k, although it does require 2 user-defined parameters

    # using K-distance graph to find appropriate value for maximum radius (0.75 is the elbow!)

    neighbors = NearestNeighbors(n_neighbors=5)
    neighbors_fit = neighbors.fit(final_data)
    distances, indices = neighbors_fit.kneighbors(final_data)
    distances = np.sort(distances[:, 4], axis=0)
    plt.plot(distances)
    plt.ylabel("4-th Nearest Neighbor Distance")
    plt.savefig("DBSCAN_elbow.png")

    # applying DBSCAN clustering
    dbscan = DBSCAN(eps=0.8, min_samples=5)
    cluster_labels = dbscan.fit_predict(final_data)

    # Evaluate with silhouette score
    cluster_mask = cluster_labels != -1
    if cluster_mask.sum() > 1:
        silhouette = silhouette_score(final_data[cluster_mask], cluster_labels[cluster_mask])
        print(f"Silhouette Score: {silhouette}")
    
    # Davies-Bouldin Index (lower is better)
    db_index = davies_bouldin_score(final_data[cluster_mask], cluster_labels[cluster_mask])
    print(f"Davies-Bouldin Index: {db_index:.3f}")

    # precip vs wind

    reduced_data = final_data[:, [0, 3]]

    noise_mask = cluster_labels == -1
    cluster_mask = cluster_labels != -1

    plt.figure(figsize=(10, 7))
    scatter = plt.scatter(reduced_data[cluster_mask, 0], reduced_data[cluster_mask, 1], 
                        c=cluster_labels[cluster_mask], cmap='viridis', 
                        s=50, label='Clusters', alpha=0.7)

    plt.scatter(reduced_data[noise_mask, 0], reduced_data[noise_mask, 1], 
                c='red', marker='X', s=200, label='Noise/Outliers')

    plt.xlabel('Precipitation (scaled)')
    plt.ylabel('Wind (scaled)')
    plt.title('DBSCAN Clustering: Precipitation vs Wind')
    plt.colorbar(scatter, label='Cluster ID')
    plt.legend()
    plt.savefig("DBSCAN_precipxwind.png")

    # Min vs Max Temp

    reduced_data = final_data[:, [1, 2]]

    noise_mask = cluster_labels == -1
    cluster_mask = cluster_labels != -1

    plt.figure(figsize=(10, 7))
    scatter = plt.scatter(reduced_data[cluster_mask, 0], reduced_data[cluster_mask, 1], 
                        c=cluster_labels[cluster_mask], cmap='viridis', 
                        s=50, label='Clusters', alpha=0.7)

    plt.scatter(reduced_data[noise_mask, 0], reduced_data[noise_mask, 1], 
                c='red', marker='X', s=200, label='Noise/Outliers')

    plt.xlabel('Max Temp (scaled)')
    plt.ylabel('Min Temp (scaled)')
    plt.title('DBSCAN Clustering: Min temp vs Max temp')
    plt.colorbar(scatter, label='Cluster ID')
    plt.legend()
    plt.savefig("DBSCAN_maxxmin.png")

    # precip vs max temp

    reduced_data = final_data[:, [0, 1]]

    noise_mask = cluster_labels == -1
    cluster_mask = cluster_labels != -1

    plt.figure(figsize=(10, 7))
    scatter = plt.scatter(reduced_data[cluster_mask, 0], reduced_data[cluster_mask, 1], 
                        c=cluster_labels[cluster_mask], cmap='viridis', 
                        s=50, label='Clusters', alpha=0.7)

    plt.scatter(reduced_data[noise_mask, 0], reduced_data[noise_mask, 1], 
                c='red', marker='X', s=200, label='Noise/Outliers')

    plt.xlabel('Precipitation (scaled)')
    plt.ylabel('Max Temp (scaled)')
    plt.title('DBSCAN Clustering: Precipitation vs Max temp')
    plt.colorbar(scatter, label='Cluster ID')
    plt.legend()
    plt.savefig("DBSCAN_precipxmax.png")

    # PCA Analysis on all features

    pca = PCA(n_components=2)
    pca_data = pca.fit_transform(final_data)

    noise_mask = cluster_labels == -1
    cluster_mask = cluster_labels != -1

    plt.figure(figsize=(10, 7))
    scatter = plt.scatter(pca_data[cluster_mask, 0], pca_data[cluster_mask, 1], 
                        c=cluster_labels[cluster_mask], cmap='viridis', 
                        s=50, label='Clusters', alpha=0.7)
    
    plt.scatter(pca_data[noise_mask, 0], pca_data[noise_mask, 1], 
                c='red', marker='X', s=200, label='Noise/Outliers', edgecolors='darkred', linewidths=2)

    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.title('DBSCAN Clustering in PCA Space')
    plt.colorbar(scatter, label='Cluster ID')
    plt.legend()
    plt.savefig("DBSCAN_pca.png")

    score = silhouette_score(pca_data, cluster_labels) 
    print(f"Silhouette Score: {score}")

    # Print summary
    n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    n_noise = list(cluster_labels).count(-1)
    print(f"Number of clusters: {n_clusters}")
    print(f"Number of noise points: {n_noise}")

    # Step 9: Interpret Clusters
    # Calculate mean values for each cluster

    # Get feature names (for reference)
    feature_names = ['Precipitation (log)', 'Temp Max', 'Temp Min', 'Wind', 
                    'Drizzle', 'Fog', 'Rain', 'Sun', 'Snow']

    # For each cluster, calculate mean of original standardized features
    for cluster_id in range(n_clusters):
        cluster_points = final_data[cluster_labels == cluster_id]
        cluster_size = len(cluster_points)
        
        # Calculate mean for each feature
        means = cluster_points.mean(axis=0)
        
        print(f"\nCluster {cluster_id} ({cluster_size} points):")
        
        # Numeric features (first 4)
        print(f"  Precipitation (log scale):  {means[0]:>7.3f}")
        print(f"  Max Temperature:            {means[1]:>7.3f}")
        print(f"  Min Temperature:            {means[2]:>7.3f}")
        print(f"  Wind Speed:                 {means[3]:>7.3f}")
        
        # Weather categories (next 5, one-hot encoded)
        weather_probs = means[4:9]
        print(f"  Weather Distribution:")
        for i, weather_type in enumerate(categories):
            print(f"    {weather_type:12s}: {weather_probs[i]*100:5.1f}%")
        
        # Interpretation
        dominant_weather = categories[np.argmax(weather_probs)]
        print(f"  → Dominant weather: {dominant_weather}")
        print(f"  → Temperature pattern: {('Cold' if means[2] < -0.5 else 'Warm' if means[2] > 0.5 else 'Mild')}")
        print(f"  → Precipitation: {('High' if means[0] > 0.3 else 'Low' if means[0] < -0.3 else 'Moderate')}")




#Standard function borrowed from preprocessing lecture SCC.403 (p.45) Week 2
def standard(data):
    standardData = data.copy()

    rows = data.shape[0]
    cols = data.shape[1]

    for j in range(cols):
        sigma = np.std(data[:,j])
        mu = np.mean(data[:,j])

        for i in range(rows):
            standardData[i,j] = (data[i,j] - mu)/sigma
    
    return standardData

if __name__ == "__main__":
    main()

