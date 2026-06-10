import os
import sys

package_dir = os.path.join(os.path.dirname(__file__), "python_packages")

if os.path.isdir(package_dir) and package_dir not in sys.path:
    sys.path.insert(0, package_dir)
