ARG SIM_IMAGE=registry.cookcloud.ru/go1-hackathon-remote-stage/go1-sim:v1.0
FROM ${SIM_IMAGE}
USER root
RUN bash -c 'source /opt/ros/humble/setup.bash && ros2 pkg prefix nav2_bringup >/dev/null 2>&1 && ros2 pkg prefix nav2_regulated_pure_pursuit_controller >/dev/null 2>&1' \
    || (apt-get update && apt-get install -y --no-install-recommends ros-humble-navigation2 ros-humble-nav2-bringup \
        && rm -rf /var/lib/apt/lists/*)
RUN SCIPY=$(python3 -c 'import numpy; print("1.15.3" if numpy.__version__.startswith("2") else "1.10.1")') && \
    (python3 -c "import scipy.spatial" 2>/dev/null || pip3 install --no-cache-dir "scipy==${SCIPY}") && \
    python3 -c "import numpy, scipy.spatial, cv2; cv2.aruco; print('numpy', numpy.__version__, 'opencv', cv2.__version__, 'ok')" && \
    bash -c 'source /opt/ros/humble/setup.bash && ros2 pkg prefix nav2_bringup && ros2 pkg prefix nav2_regulated_pure_pursuit_controller && ros2 pkg prefix nav2_smac_planner'
COPY odom_core.py t5_odom_node.py aruco_node.py t5_launch.py nav2_params.yaml nav_bt.xml t5_judge.py /opt/t5/
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
USER ros
ENTRYPOINT ["/entrypoint.sh"]
CMD ["T5"]
