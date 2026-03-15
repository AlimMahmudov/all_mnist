import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if ROOT not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from mysite.frontend.cifar10 import check_cifar10
from mysite.frontend.cifar100 import check_cifar100
from mysite.frontend.fashion import check_fashion
from mysite.frontend.numbers import check_numbers


with st.sidebar:
    name = st.radio('ML models:', ['Info', 'Cifar10', 'Cifar100', 'Fashion', 'Numbers'])

if name == 'Info':
    st.title('Welcome to ML models')

    st.markdown("""
     * **🖼️ Cifar10** — Классификация объектов (машины, животные).
     * **🖼️ Cifar100** — Классификация объектов (машины, животные).
     * **👕 Fashion** — Распознавание типов одежды.
     * **🔢 Numbers** — Классификация рукописных цифр.
    """)


elif name == 'Cifar10':
    check_cifar10()

elif name == 'Cifar100':
    check_cifar100()

elif name == 'Fashion':
    check_fashion()

elif name == 'Numbers':
    check_numbers()

