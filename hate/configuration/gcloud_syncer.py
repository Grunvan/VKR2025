import os
import subprocess


class GCloudSync:
    def sync_folder_to_gcloud(self, gcp_bucket_url, filepath, filename):
        src = os.path.join(filepath, filename)
        subprocess.run(["gsutil", "cp", src, f"gs://{gcp_bucket_url}/"], check=True)

    def sync_folder_from_gcloud(self, gcp_bucket_url, filename, destination):
        dst = os.path.join(destination, filename)
        subprocess.run(["gsutil", "cp", f"gs://{gcp_bucket_url}/{filename}", dst], check=True)
