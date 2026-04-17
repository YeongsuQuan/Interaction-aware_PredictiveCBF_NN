from setuptools import setup, find_packages

setup(
    name="highway_env_LC",
    version="0.0.1",
    packages=["highway_env_LC"],  # explicitly include only the main package
    install_requires=[
        "highway-env>=1.10.0",  # Updated to avoid gymnasium compatibility issues
    ],
)