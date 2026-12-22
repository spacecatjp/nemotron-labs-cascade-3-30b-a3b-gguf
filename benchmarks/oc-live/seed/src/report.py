from orders import count_orders

def summarize(orders):
    return {"count": count_orders(orders)}
