def pytest_addoption(parser):
    parser.addoption("--golden-1124", help="11 月 24 日原始 C68 频谱目录")
    parser.addoption("--golden-1125", help="11 月 25 日原始 C68 频谱目录")
    parser.addoption("--golden-reference", help="全精度参考数据目录，包含 1124.json 与 1125.json")
