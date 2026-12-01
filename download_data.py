from sales_prediction.data import ensure_dataset


if __name__ == "__main__":
    path = ensure_dataset()
    print(f"UCI Online Retail dataset is ready: {path}")
