from pyspark.sql import SparkSession

# Input paths for augmented dataset and aggregates
AUGMENTED_INPUT = "file:///Users/sayali/Documents/cloud_technologies/image_pipeline/output/chest_xray_curated_augmented"
AGGREGATES_INPUT = "file:///Users/sayali/Documents/cloud_technologies/image_pipeline/output/aggregates"

# Step 1: Start Spark session for reporting
# Smaller memory settings are fine here since we are only reading and summarizing
spark = SparkSession.builder \
    .appName("ChestXRay-Report") \
    .config("spark.driver.memory", "2g") \
    .config("spark.sql.shuffle.partitions", "4") \
    .getOrCreate()

# Step 2: Read augmented dataset and aggregates from parquet
combined = spark.read.parquet(AUGMENTED_INPUT)
aggregates = spark.read.parquet(AGGREGATES_INPUT)

# Step 3: Show sample rows from curated dataset
# Display key columns for inspection:
# - path: image file path
# - split: train/test/val
# - label: NORMAL/PNEUMONIA
# - augmented: True if synthetic (flipped), False if original
# - pixel_mean, pixel_std: sanity check statistics
print("Sample rows from combined curated dataset")
combined.select("path", "split", "label", "augmented", "pixel_mean", "pixel_std").show(10, truncate=False)

# Step 4: Show aggregates by split, label, augmented
# Aggregates include:
# - image_count: number of images
# - avg_pixel_mean: average pixel intensity across images
# - avg_pixel_std: average pixel variation
print("Aggregates by split, label, augmented")
aggregates.orderBy("split", "label", "augmented").show(50, truncate=False)

# Step 5: Compute overall dataset statistics
# Total number of rows (images)
total_images = combined.count()
# Number of augmented rows (created via flip augmentation)
aug_images = combined.filter("augmented = true").count()
# Class distribution counts
normal_count = combined.filter("label = 'NORMAL'").count()
pneumonia_count = combined.filter("label = 'PNEUMONIA'").count()

# Step 6: Print summary report
print(f"Total rows in curated dataset: {total_images}")
print(f"Rows created by augmentation: {aug_images}")
print(f"Class distribution: NORMAL={normal_count}, PNEUMONIA={pneumonia_count}")
