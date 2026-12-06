from setuptools import find_packages, setup

with open("requirements.txt") as f:
    install_requires = [
        line.strip()
        for line in f
        if line.strip() and not line.startswith("-e") and not line.startswith("#")
    ]

setup(
    name="PocketDoc",
    version="0.0.1",
    author_email="swappycodes@gmail.com",
    packages=find_packages(),
    install_requires=install_requires,
)
