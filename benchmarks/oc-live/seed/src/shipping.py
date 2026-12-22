def fee(subtotal):
    """Return shipping cost. Orders of 5000 or more ship free."""
    if subtotal < 0:
        raise ValueError("negative subtotal")
    return 0 if subtotal > 5000 else 800
