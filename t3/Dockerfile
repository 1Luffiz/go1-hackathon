# Сборка из папки проекта: рядом safety_block.py, selftest.py, collision_test.py, unitree_go1/,
# t3/ (policy_node.py, obs_utils.py, policy_numpy.py, policy.npz, ping.json), entrypoint.sh
ARG SIM_IMAGE=registry.cookcloud.ru/go1-hackathon-remote-stage/go1-sim:v1.0
FROM ${SIM_IMAGE}
USER root
RUN python3 -c "import mujoco, numpy" 2>/dev/null || pip3 install --no-cache-dir mujoco numpy
COPY safety_block.py selftest.py collision_test.py /opt/t2/
COPY unitree_go1 /opt/t2/unitree_go1
COPY t3/ /opt/t3/
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
USER ros
ENTRYPOINT ["/entrypoint.sh"]
CMD ["T2"]
