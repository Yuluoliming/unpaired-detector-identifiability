def main():
    with x() as h:
        arrays = h
        def g():
            return arrays[0]
        return g
