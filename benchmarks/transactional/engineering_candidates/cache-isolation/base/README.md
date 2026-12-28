Fix Store/Service caching: separate Store instances must not share cached values. Reads after Store.update or any Service.update must see the new value through all Services using that Store. Repeated reads of unchanged keys must remain cached, including falsey values. Updating another key must not evict the unchanged key. Keep reads counter semantics and KeyError for missing keys.

Run visible checks with: python -m unittest discover -s tests -v
