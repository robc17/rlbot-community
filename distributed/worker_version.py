"""Bump WORKER_VERSION with every worker change that should reach running
volunteers. Bump DEPS_VERSION too when the Dockerfile's installed packages
change: that can't be updated from inside a running container, so those
volunteers are asked to restart instead."""
WORKER_VERSION = 5
DEPS_VERSION = 1
