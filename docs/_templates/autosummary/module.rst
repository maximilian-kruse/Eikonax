{{ fullname | escape | underline }}

{% set functions = (functions + extra_functions.get(fullname, [])) | unique | sort %}

.. automodule:: {{ fullname }}
   :no-members:

.. currentmodule:: {{ fullname }}

{% if classes or exceptions %}
.. rubric:: Classes

.. autosummary::
   :nosignatures:
{% for item in exceptions %}
   {{ item }}
{%- endfor %}
{% for item in classes %}
   {{ item }}
{%- endfor %}
{% endif %}
{% if functions %}
.. rubric:: Functions

.. autosummary::
   :nosignatures:
{% for item in functions %}
   {{ item }}
{%- endfor %}
{% endif %}

{% for item in exceptions %}
.. autoexception:: {{ item }}
{% endfor %}
{% for item in classes %}
.. autoclass:: {{ item }}
{% endfor %}
{% for item in functions %}
.. autofunction:: {{ item }}
{% endfor %}
