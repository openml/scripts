import socket
from concurrent.futures import ThreadPoolExecutor, as_completed

from loguru import logger

from s3_helper import create_s3_client


def resolve_to_localhost():
    _original_getaddrinfo = socket.getaddrinfo

    def _patched_getaddrinfo(host, port, *args, **kwargs):
        if host not in ("openml1-op01.win.tue.nl",):
            host = "127.0.0.1"
        return _original_getaddrinfo(host, port, *args, **kwargs)

    socket.getaddrinfo = _patched_getaddrinfo


def main():
    resolve_to_localhost()
    s3_client = create_s3_client()
    logger.info("Listing buckets")
    response = s3_client.list_buckets()
    buckets = [bucket["Name"] for bucket in response.get("Buckets", [])
               if (bucket["Name"].startswith("dataset") or bucket["Name"].startswith("run")) and
               bucket["Name"] not in ("datasets", "runs", "dataset20", "dataset30", "dataset61")]
    logger.info(f"Found {len(buckets)} buckets")

    n_completed = 0
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(lambda b: s3_client.delete_bucket_policy(Bucket=b), b)
                   for b in buckets]
        for _ in as_completed(futures):
            n_completed += 1
            if n_completed % 100 == 0:
                logger.info(f"{n_completed} / {len(buckets)}...")
    logger.info("Done!")



if __name__ == '__main__':
    main()
