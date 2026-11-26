#!/usr/bin/env bash
# Temporary outbound sharing for this robot; no IP/DHCP or persistent changes.
set -euo pipefail

if (( EUID != 0 )); then
  printf 'Run with sudo: sudo bash %q start|stop\n' "$0" >&2
  exit 1
fi

state_dir=/run/fr3-update-network
robot_ip=172.16.0.2/32
robot_interface=enp4s0
internet_interface=wlo1
marker=fr3-update-network

tcp_rule=(-i "$robot_interface" -o "$internet_interface" -s "$robot_ip"
  -p tcp -m multiport --dports 53,80,443,8883 -m comment --comment "$marker" -j ACCEPT)
dns_rule=(-i "$robot_interface" -o "$internet_interface" -s "$robot_ip"
  -d 8.8.8.8/32 -p udp --dport 53 -m comment --comment "$marker" -j ACCEPT)
reply_rule=(-i "$internet_interface" -o "$robot_interface" -d "$robot_ip"
  -m conntrack --ctstate ESTABLISHED,RELATED -m comment --comment "$marker" -j ACCEPT)
nat_rule=(-s "$robot_ip" -o "$internet_interface" -m comment --comment "$marker" -j MASQUERADE)

remove_rule() {
  local table=$1 chain=$2
  shift 2
  if iptables -w 5 -t "$table" -C "$chain" "$@" 2>/dev/null; then
    iptables -w 5 -t "$table" -D "$chain" "$@"
  fi
}

stop_sharing() {
  if [[ ! -f "$state_dir/previous_ip_forward" ]]; then
    printf 'No active sharing state found.\n'
    return
  fi
  remove_rule filter FORWARD "${tcp_rule[@]}"
  remove_rule filter FORWARD "${dns_rule[@]}"
  remove_rule filter FORWARD "${reply_rule[@]}"
  remove_rule nat POSTROUTING "${nat_rule[@]}"
  local previous
  previous=$(cat "$state_dir/previous_ip_forward")
  [[ "$previous" == 0 || "$previous" == 1 ]]
  sysctl -q -w "net.ipv4.ip_forward=$previous"
  rm "$state_dir/previous_ip_forward"
  rmdir "$state_dir"
  printf 'Removed this script\x27s rules and restored ip_forward=%s.\n' "$previous"
}

case "${1:-}" in
  start)
    if [[ -f "$state_dir/previous_ip_forward" ]]; then
      printf 'Sharing is already configured. Use stop before reconfiguring.\n'
      exit 0
    fi
    ip -4 address show dev "$robot_interface" | grep -q '172\.16\.0\.1/24'
    ip -4 route get 1.1.1.1 | grep -q "dev $internet_interface"
    # Refuse pre-existing matching rules without our rollback state.
    for kind in tcp dns reply nat; do
      case "$kind" in
        tcp) table=filter; chain=FORWARD; rule=("${tcp_rule[@]}");;
        dns) table=filter; chain=FORWARD; rule=("${dns_rule[@]}");;
        reply) table=filter; chain=FORWARD; rule=("${reply_rule[@]}");;
        nat) table=nat; chain=POSTROUTING; rule=("${nat_rule[@]}");;
      esac
      if iptables -w 5 -t "$table" -C "$chain" "${rule[@]}" 2>/dev/null; then
        printf 'Matching rule already exists; refusing to change its ownership.\n' >&2
        exit 1
      fi
    done
    install -d -m 700 "$state_dir"
    sysctl -n net.ipv4.ip_forward > "$state_dir/previous_ip_forward"
    trap 'status=$?; trap - ERR INT TERM; stop_sharing; exit "$status"' ERR
    trap 'trap - ERR INT TERM; stop_sharing; exit 130' INT TERM
    iptables -w 5 -t nat -A POSTROUTING "${nat_rule[@]}"
    iptables -w 5 -I FORWARD 1 "${reply_rule[@]}"
    iptables -w 5 -I FORWARD 1 "${dns_rule[@]}"
    iptables -w 5 -I FORWARD 1 "${tcp_rule[@]}"
    sysctl -q -w net.ipv4.ip_forward=1
    trap - ERR INT TERM
    printf 'Enabled temporary sharing: robot 172.16.0.2 -> enp4s0 -> wlo1.\n'
    printf 'Refresh Software Updates to check Franka World connectivity.\n'
    ;;
  stop) stop_sharing;;
  *) printf 'Usage: sudo bash %q start|stop\n' "$0" >&2; exit 2;;
esac
