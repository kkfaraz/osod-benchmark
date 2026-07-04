from setuptools import setup, find_packages

setup(
    name="osod_benchmark",
    version="0.1.0",
    description="End-to-end research repository for Open-Set Object Detection comparative analysis.",
    author="Muhammad Faraz, Muhammad Haseeb Butt, Muhammad Abdullah, Abdul Manan",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "numpy>=1.21.0",
        "matplotlib>=3.5.0",
        "plotly>=5.9.0",
        "pyyaml>=6.0",
        "tqdm>=4.64.0",
        "pandas>=1.3.0",
        "opencv-python>=4.5.0",
        "pycocotools>=2.0.6",
    ],
    entry_points={
        'console_scripts': [
            'osod_evaluate=scripts.evaluate:main',
        ],
    },
)
