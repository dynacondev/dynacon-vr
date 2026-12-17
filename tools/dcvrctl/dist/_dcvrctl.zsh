#compdef dcvrctl


#
# _dcvrctl() {
#   local context state line
#

#     unpair)
#       _arguments \
#         '2:headset:_dcvr_headsets'
#       ;;
#
#     rename)
#       _arguments \
#         '2:headset:_dcvr_headsets' \
#         '3:new headset name:'
#       ;;
#
#     list-paired)
#       local args; args=(
#           "-k:Show public keys"
#           "--keys:Show public keys"
#         )
#       _describe -t args 'arg' args
#       ;;
#
#     tab)
#       _arguments \
#         '2:tab:_dcvr_tabs'
#       ;;
#

(( $+functions[_dcvrctl_pair] )) ||
_dcvrctl_pair(){
    _arguments \
        '(-)'{-h,--help}'[Print help]' \
        '(-d --duration=)'{-d,--duration}'[Duration in minutes to allow new connections or \"unlimited\" (default: 2)]:duration:compadd -o nosort unlimited $(seq 0 10)'
}


(( $+functions[_dcvrctl_unpair] )) ||
_dcvrctl_unpair(){
    _arguments \
        '(-)'{-h,--help}'[Print help]' \
        '*::headset:_dcvr_headsets'
}


(( $+functions[_dcvrctl_rename] )) ||
_dcvrctl_rename(){
    _arguments \
        '(-)'{-h,--help}'[Print help]' \
        '1::headset:_dcvr_headsets' \
        '2::name'
}


(( $+functions[_dcvrctl_list-paired] )) ||
_dcvrctl_list-paired(){
    _arguments \
        '(-)'{-h,--help}'[Print help]' \
        '(-)'{-k,--keys}'[Show public keys]'
}

(( $+functions[_dcvrctl_stop-server] )) ||
_dcvrctl_stop-server(){
    _arguments \
        '(-)'{-h,--help}'[Print help]'
}

(( $+functions[_dcvrctl_disconnect] )) ||
_dcvrctl_disconnect(){
    _arguments \
        '(-)'{-h,--help}'[Print help]'
}

(( $+functions[_dcvrctl_tab] )) ||
_dcvrctl_tab(){
    _arguments \
        '(-)'{-h,--help}'[Print help]' \
        '*::tab:_dcvr_tabs'
}

(( $+functions[_dcvrctl_tabs] )) ||
_dcvr_tabs() {
  local -a tabs

  tabs=(
    "hidden"
    "overlay_only"
    "compact"
    "stats"
    "settings"
    "foveation_settings"
    "applications"
    "application_launcher"
  )
  _describe -t tabs 'tab' tabs
}

(( $+functions[_dcvrctl_headsets] )) ||
_dcvr_headsets() {
  local -a headsets

  headsets=("${(@f)$(
      dcvrctl list-paired 2>/dev/null | tail -n +2 | awk '{print $1 ":" substr($0, index($0,$2))}'
  )}")

  _describe -t headsets 'headset' headsets
}

(( $+functions[_dcvrctl_commands] )) ||
_dcvrctl_commands(){
    local -a _dcvrctl_cmds
    _dcvrctl_cmds=(
         'pair:Allow a new headset to connect'
         'unpair:Remove a headset'
         'rename:Rename a headset'
         'list-paired:List headsets allowed to connect'
         'stop-server:Stop wivrn-server process'
         'disconnect:Disconnect headset'
         'tab:Show or set current tab on headset'
    )

    if ((CURRENT == 1)); then
        _describe -t commands 'dcvrctl commands' _dcvrctl_cmds
    else
        local curcontext="$curcontext"
        cmd="${${_dcvrctl_cmds[(r)$words[1]:*]%%:*}}"
        if (($#cmd)); then
            if (( $+functions[_dcvrctl_$cmd] )); then
                _dcvrctl_$cmd
            else
                _message "no options for $cmd"
            fi
        else
            _message "no more options"
        fi
    fi
}

_arguments \
    '(- *)--help[Print help text]' \
    '*::dcvrctl commands:_dcvrctl_commands'
