def main():
    arrays = 1
    def f():
        def g():
            return arrays
        return g
    return f
