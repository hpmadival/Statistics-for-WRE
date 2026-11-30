# Tools for maintaining the course

- `lesson-sources/`: the lessons as plain Python files (percent format). Edit these, not the notebooks.
- `make_notebooks.py`: builds the Colab notebooks in `notebooks/` (adds the Colab button and the setup cell).

To test every notebook with the local data:

```
python tools/make_notebooks.py
COURSE_DATA=$PWD/data/ jupyter nbconvert --to notebook --execute notebooks/*.ipynb --output-dir /tmp/check
```
