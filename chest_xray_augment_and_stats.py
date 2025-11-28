import cv2
import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, FloatType, StructType, StructField, DoubleType

# Input/Output paths
CURATED_INPUT = "file:///Users/sayali/Documents/cloud_technologies/image_pipeline/output/chest_xray_curated"
AUGMENTED_OUTPUT = "file:///Users/sayali/Documents/cloud_technologies/image_pipeline/output/chest_xray_curated_augmented"
AGGREGATES_OUTPUT = "file:///Users/sayali/Documents/cloud_technologies/image_pipeline/output/aggregates"

# Target image size for augmentation
IMG_SIZE = (128, 128)

# Step 1: Start Spark session
spark = SparkSession.builder \
    .appName("ChestXRay-Augment-Stats") \
    .config("spark.driver.memory", "4g") \
    .config("spark.executor.memory", "4g") \
    .config("spark.sql.shuffle.partitions", "8") \
    .getOrCreate()

# Step 2: Read curated dataset from parquet
df = spark.read.parquet(CURATED_INPUT)

# Step 3: Define augmentation function (horizontal flip)
def flip_image(path):
    try:
        # Read image in grayscale (single channel)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        # Resize to fixed size (128x128)
        img = cv2.resize(img, IMG_SIZE)
        # Apply horizontal flip (mirror image)
        img = cv2.flip(img, 1)
        # Normalize pixel values to [0,1]
        img = img.astype("float32") / 255.0
        # Flatten 2D image into 1D feature vector
        return img.flatten().tolist()
    except Exception:
        return None

# Register UDF for Spark
flip_udf = F.udf(flip_image, ArrayType(FloatType()))

# Step 4: Create augmented rows (train split only)
aug_train = (
    df.filter(F.col("split") == "train") # only augment training data
      .withColumn("features_aug", flip_udf(F.col("path"))) # applying flip UDF
      .dropna(subset=["features_aug"])       # drop failed decodes
      .drop("features")                      # remove old features
      .withColumnRenamed("features_aug", "features")  # rename augmented features
      .withColumn("augmented", F.lit(True))   # mark as augmented
)

# Step 5: Mark original rows as not augmented
original = df.withColumn("augmented", F.lit(False))

# Step 6: Combine original + augmented datasets
combined = original.unionByName(aug_train, allowMissingColumns=True)

# Step 7: Compute pixel statistics (mean, std) for sanity checks
def pixel_stats(features):
    if features is None or len(features) == 0:
        return (None, None)
    arr = np.array(features, dtype=np.float32)
    return (float(arr.mean()), float(arr.std()))

# Schema for pixel stats
stats_schema = StructType([
    StructField("mean", DoubleType(), True),
    StructField("std", DoubleType(), True),
])

# Register UDF for pixel stats
@F.udf(returnType=stats_schema)
def stats_udf(features):
    m, s = pixel_stats(features)
    return {"mean": m, "std": s}

# Apply pixel stats UDF
combined = combined.withColumn("pixel_stats", stats_udf(F.col("features")))
combined = combined.withColumn("pixel_mean", F.col("pixel_stats.mean"))
combined = combined.withColumn("pixel_std", F.col("pixel_stats.std")).drop("pixel_stats")

# Step 8: Write augmented dataset to parquet
combined.write.mode("overwrite").parquet(AUGMENTED_OUTPUT)

# Step 9: Compute aggregates for reporting
aggregates = (
    combined.groupBy("split", "label", "augmented")
            .agg(
                F.count("*").alias("image_count"),
                F.mean("pixel_mean").alias("avg_pixel_mean"),
                F.mean("pixel_std").alias("avg_pixel_std")
            )
)

# Save aggregates to parquet
aggregates.write.mode("overwrite").parquet(AGGREGATES_OUTPUT)

print("Augmentation and stats complete. Augmented parquet and aggregates saved.")
