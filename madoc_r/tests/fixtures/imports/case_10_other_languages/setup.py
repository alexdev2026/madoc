from setuptools import Extension, setup

setup(ext_modules=[Extension('pkg._speedups', ['native/speedups.c'])])
