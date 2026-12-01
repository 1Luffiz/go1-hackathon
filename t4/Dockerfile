ARG SIM_IMAGE=registry.cookcloud.ru/go1-hackathon-remote-stage/go1-sim:v1.0
FROM ${SIM_IMAGE}
USER root
RUN SCIPY=$(python3 -c 'import numpy; print("1.15.3" if numpy.__version__.startswith("2") else "1.10.1")') && \
    (python3 -c "import scipy.spatial" 2>/dev/null || pip3 install --no-cache-dir "scipy==${SCIPY}") && \
    python3 -c "import numpy, scipy.spatial; print('numpy', numpy.__version__, 'scipy ok')"
COPY odom_core.py t4_odom_node.py t4_judge.py /opt/t4/
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
USER ros
ENTRYPOINT ["/entrypoint.sh"]
CMD ["T4"]
