from setuptools import setup, find_packages

setup(
    name='md2rag',
    version='1.0.0',
    packages=find_packages(),
    install_requires=[
        'click>=8.0',
        'rich>=13.0',
        'questionary>=2.0',
        'pyyaml>=6.0',
        'openai>=1.0',
        'requests>=2.25',
    ],
    entry_points={
        'console_scripts': [
            'md2rag=md2rag.cli:cli',
        ],
    },
    description='Markdown to RAG-ready JSON/JSONL converter (Refactored)',
    author='tunjayoff',
    python_requires='>=3.8',
)
